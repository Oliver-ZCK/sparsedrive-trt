#!/usr/bin/env python3
"""Generate the TensorRT DeformableAggregation plugin source.

The plugin implements the upstream SparseDrive CUDA kernel and additionally
supports FP16 inputs by accumulating in FP32 and converting once at the end.
"""

import argparse
from pathlib import Path

TEMPLATE = r'''// TensorRT plugin for SparseDrive DeformableAggregation.
//
// The CUDA kernel mirrors the upstream SparseDrive implementation. FP16 inputs
// are accumulated in an FP32 workspace and converted to the output type once,
// which keeps the FP16 path numerically close to the FP32 path.

#include "NvInfer.h"
#include "NvInferPlugin.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <string>

using namespace nvinfer1;

namespace sparsedrive_daf {

constexpr char const* kPLUGIN_NAME{"deformable_aggregation"};
constexpr char const* kPLUGIN_VERSION{"1"};
constexpr char const* kPLUGIN_NAMESPACE{""};

template <typename T>
__device__ __forceinline__ float to_float(T value) {
  return static_cast<float>(value);
}

template <typename T>
__device__ __forceinline__ T from_float(float value) {
  return static_cast<T>(value);
}

template <typename T>
__device__ __forceinline__ float bilinear_sampling(
    const T* bottom_data, const int height, const int width,
    const int num_embeds, const float h_im, const float w_im,
    const int base_ptr) {
  const int h_low = floorf(h_im);
  const int w_low = floorf(w_im);
  const int h_high = h_low + 1;
  const int w_high = w_low + 1;

  const float lh = h_im - h_low;
  const float lw = w_im - w_low;
  const float hh = 1 - lh, hw = 1 - lw;

  const int w_stride = num_embeds;
  const int h_stride = width * w_stride;
  const int h_low_ptr_offset = h_low * h_stride;
  const int h_high_ptr_offset = h_low_ptr_offset + h_stride;
  const int w_low_ptr_offset = w_low * w_stride;
  const int w_high_ptr_offset = w_low_ptr_offset + w_stride;

  float v1 = 0;
  if (h_low >= 0 && w_low >= 0) {
    v1 = to_float(bottom_data[h_low_ptr_offset + w_low_ptr_offset + base_ptr]);
  }
  float v2 = 0;
  if (h_low >= 0 && w_high <= width - 1) {
    v2 = to_float(bottom_data[h_low_ptr_offset + w_high_ptr_offset + base_ptr]);
  }
  float v3 = 0;
  if (h_high <= height - 1 && w_low >= 0) {
    v3 = to_float(bottom_data[h_high_ptr_offset + w_low_ptr_offset + base_ptr]);
  }
  float v4 = 0;
  if (h_high <= height - 1 && w_high <= width - 1) {
    v4 = to_float(bottom_data[h_high_ptr_offset + w_high_ptr_offset + base_ptr]);
  }

  const float w1 = hh * hw, w2 = hh * lw, w3 = lh * hw, w4 = lh * lw;
  return w1 * v1 + w2 * v2 + w3 * v3 + w4 * v4;
}

template <typename T>
__global__ void deformable_aggregation_kernel(
    const int64_t num_kernels,
    float* output,
    const T* mc_ms_feat,
    const int* spatial_shape,
    const int* scale_start_index,
    const float* sample_location,
    const float* weights,
    int batch_size,
    int num_cams,
    int num_feat,
    int num_embeds,
    int num_scale,
    int num_anchors,
    int num_pts,
    int num_groups) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= num_kernels) return;

  const float weight = *(weights + idx / (num_embeds / num_groups));
  const int channel_index = idx % num_embeds;
  idx /= num_embeds;
  const int scale_index = idx % num_scale;
  idx /= num_scale;

  const int cam_index = idx % num_cams;
  idx /= num_cams;
  const int pts_index = idx % num_pts;
  idx /= num_pts;

  int anchor_index = idx % num_anchors;
  idx /= num_anchors;
  const int batch_index = idx % batch_size;

  anchor_index = batch_index * num_anchors + anchor_index;
  const int loc_offset = ((anchor_index * num_pts + pts_index) * num_cams + cam_index) << 1;

  const float loc_w = sample_location[loc_offset];
  if (loc_w <= 0 || loc_w >= 1) return;
  const float loc_h = sample_location[loc_offset + 1];
  if (loc_h <= 0 || loc_h >= 1) return;

  int cam_scale_index = cam_index * num_scale + scale_index;
  const int value_offset =
      (batch_index * num_feat + scale_start_index[cam_scale_index]) * num_embeds + channel_index;

  cam_scale_index = cam_scale_index << 1;
  const int h = spatial_shape[cam_scale_index];
  const int w = spatial_shape[cam_scale_index + 1];

  const float h_im = loc_h * h - 0.5;
  const float w_im = loc_w * w - 0.5;

  atomicAdd(
      output + anchor_index * num_embeds + channel_index,
      bilinear_sampling<T>(mc_ms_feat, h, w, num_embeds, h_im, w_im, value_offset) * weight);
}

template <typename T>
__global__ void convert_kernel(
    const int64_t num_elements, const float* input, T* output) {
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= num_elements) return;
  output[idx] = from_float<T>(input[idx]);
}

void launch_deformable_aggregation(
    float* output,
    const void* mc_ms_feat,
    const int* spatial_shape,
    const int* scale_start_index,
    const float* sample_location,
    const float* weights,
    int batch_size,
    int num_cams,
    int num_feat,
    int num_embeds,
    int num_scale,
    int num_anchors,
    int num_pts,
    int num_groups,
    bool half_input,
    cudaStream_t stream) {
  const int64_t num_kernels =
      static_cast<int64_t>(batch_size) * num_pts * num_embeds * num_anchors * num_cams * num_scale;
  const int64_t num_blocks = (num_kernels + 127) / 128;
  if (num_blocks > static_cast<int64_t>(0xffffffffu)) {
    return;
  }
  if (half_input) {
    deformable_aggregation_kernel<__half><<<static_cast<unsigned int>(num_blocks), 128, 0, stream>>>(
        num_kernels, output, reinterpret_cast<const __half*>(mc_ms_feat), spatial_shape,
        scale_start_index, sample_location, weights, batch_size, num_cams, num_feat,
        num_embeds, num_scale, num_anchors, num_pts, num_groups);
  } else {
    deformable_aggregation_kernel<float><<<static_cast<unsigned int>(num_blocks), 128, 0, stream>>>(
        num_kernels, output, reinterpret_cast<const float*>(mc_ms_feat), spatial_shape,
        scale_start_index, sample_location, weights, batch_size, num_cams, num_feat,
        num_embeds, num_scale, num_anchors, num_pts, num_groups);
  }
}

template <typename T>
void convert_buffer(const float* input, T* output, int64_t num_elements, cudaStream_t stream) {
  const int64_t num_blocks = (num_elements + 255) / 256;
  convert_kernel<T><<<static_cast<unsigned int>(num_blocks), 256, 0, stream>>>(
      num_elements, input, output);
}

class DeformableAggregationPlugin final : public IPluginV2DynamicExt {
 public:
  DeformableAggregationPlugin() = default;
  DeformableAggregationPlugin(void const*, size_t) {}

  int32_t getNbOutputs() const noexcept override { return 1; }
  int32_t initialize() noexcept override { return 0; }
  void terminate() noexcept override {}
  void destroy() noexcept override { delete this; }

  char const* getPluginType() const noexcept override { return kPLUGIN_NAME; }
  char const* getPluginVersion() const noexcept override { return kPLUGIN_VERSION; }
  char const* getPluginNamespace() const noexcept override { return kPLUGIN_NAMESPACE; }
  void setPluginNamespace(char const*) noexcept override {}

  DimsExprs getOutputDimensions(
      int32_t index, DimsExprs const* inputs, int32_t nbInputs, IExprBuilder&) noexcept override {
    DimsExprs output;
    output.nbDims = 3;
    output.d[0] = inputs[0].d[0];
    output.d[1] = inputs[3].d[1];
    output.d[2] = inputs[0].d[2];
    return output;
  }

  DataType getOutputDataType(int32_t index, DataType const* inputTypes, int32_t nbInputs) const noexcept override {
    return inputTypes[0];
  }

  bool supportsFormatCombination(
      int32_t pos, PluginTensorDesc const* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept override {
    if (inOut[pos].format != PluginFormat::kLINEAR) return false;
    if (pos == 1 || pos == 2) return inOut[pos].type == DataType::kINT32;
    if (pos == 3 || pos == 4) return inOut[pos].type == DataType::kFLOAT;
    if (pos == 0) {
      // The kernel uses one output conversion path selected by the feature
      // type; TensorRT validates that the later output matches this choice.
      return inOut[pos].type == DataType::kFLOAT || inOut[pos].type == DataType::kHALF;
    }
    if (pos == nbInputs) {
      return (inOut[pos].type == DataType::kFLOAT || inOut[pos].type == DataType::kHALF) &&
             inOut[pos].type == inOut[0].type;
    }
    return false;
  }

  void configurePlugin(
      DynamicPluginTensorDesc const*, int32_t, DynamicPluginTensorDesc const*, int32_t) noexcept override {}

  size_t getWorkspaceSize(
      PluginTensorDesc const* inputs, int32_t nbInputs,
      PluginTensorDesc const* outputs, int32_t nbOutputs) const noexcept override {
    if (inputs[0].type != DataType::kHALF) {
      return 0;
    }
    // FP32 accumulation buffer for the FP16 path.
    const int64_t elements =
        static_cast<int64_t>(inputs[0].dims.d[0]) * inputs[3].dims.d[1] * inputs[0].dims.d[2];
    return static_cast<size_t>(elements) * sizeof(float);
  }

  int32_t enqueue(
      PluginTensorDesc const* inputDesc, PluginTensorDesc const* outputDesc,
      void const* const* inputs, void* const* outputs, void* workspace,
      cudaStream_t stream) noexcept override {
    auto const* spatial_shape = static_cast<int32_t const*>(inputs[1]);
    auto const* scale_start_index = static_cast<int32_t const*>(inputs[2]);
    auto const* sampling_location = static_cast<float const*>(inputs[3]);
    auto const* weights = static_cast<float const*>(inputs[4]);

    const int batch_size = inputDesc[0].dims.d[0];
    const int num_feat = inputDesc[0].dims.d[1];
    const int num_embeds = inputDesc[0].dims.d[2];
    const int num_cams = inputDesc[1].dims.d[0];
    const int num_scale = inputDesc[1].dims.d[1];
    const int num_anchors = inputDesc[3].dims.d[1];
    const int num_pts = inputDesc[3].dims.d[2];
    const int num_groups = inputDesc[4].dims.d[5];

    const int64_t output_elements = static_cast<int64_t>(batch_size) * num_anchors * num_embeds;
    const bool half_input = inputDesc[0].type == DataType::kHALF;

    if (half_input) {
      auto* accumulator = static_cast<float*>(workspace);
      cudaMemsetAsync(accumulator, 0, output_elements * sizeof(float), stream);
      launch_deformable_aggregation(
          accumulator, inputs[0], spatial_shape, scale_start_index, sampling_location, weights,
          batch_size, num_cams, num_feat, num_embeds, num_scale, num_anchors, num_pts, num_groups,
          true, stream);
      convert_buffer<__half>(
          accumulator, static_cast<__half*>(outputs[0]), output_elements, stream);
    } else {
      auto* output = static_cast<float*>(outputs[0]);
      cudaMemsetAsync(output, 0, output_elements * sizeof(float), stream);
      launch_deformable_aggregation(
          output, inputs[0], spatial_shape, scale_start_index, sampling_location, weights,
          batch_size, num_cams, num_feat, num_embeds, num_scale, num_anchors, num_pts, num_groups,
          false, stream);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
  }

  size_t getSerializationSize() const noexcept override { return 0; }
  void serialize(void*) const noexcept override {}
  IPluginV2DynamicExt* clone() const noexcept override { return new DeformableAggregationPlugin(); }

 private:
  std::string mNamespace;
};

class DeformableAggregationCreator final : public IPluginCreator {
 public:
  DeformableAggregationCreator() {
    mFC.nbFields = 0;
    mFC.fields = nullptr;
  }

  char const* getPluginName() const noexcept override { return kPLUGIN_NAME; }
  char const* getPluginVersion() const noexcept override { return kPLUGIN_VERSION; }
  char const* getPluginNamespace() const noexcept override { return kPLUGIN_NAMESPACE; }
  void setPluginNamespace(char const*) noexcept override {}
  PluginFieldCollection const* getFieldNames() noexcept override { return &mFC; }

  IPluginV2DynamicExt* createPlugin(char const*, PluginFieldCollection const*) noexcept override {
    return new DeformableAggregationPlugin();
  }

  IPluginV2DynamicExt* deserializePlugin(char const*, void const* serialData, size_t serialLength) noexcept override {
    return new DeformableAggregationPlugin(serialData, serialLength);
  }

 private:
  PluginFieldCollection mFC{};
};

REGISTER_TENSORRT_PLUGIN(DeformableAggregationCreator);

}  // namespace sparsedrive_daf
'''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as f:
        f.write(TEMPLATE)
    print(f"wrote {args.output} ({len(TEMPLATE)} bytes)")


if __name__ == "__main__":
    main()