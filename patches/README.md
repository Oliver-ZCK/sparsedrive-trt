# 上游兼容补丁

对 [swc-17/SparseDrive](https://github.com/swc-17/SparseDrive) 的修改，集中为单一补丁文件，在上游 clone 内应用：

```bash
cd ~/projects/SparseDrive
git apply ~/projects/sparsedrive-trt/patches/0001-sparsedrive-compat-patches.patch
```

| 修改点 | 目的 |
|---|---|
| converter：map expansion 缺失时降级为空标注 | 无地图 GT 也可生成检测 info |
| converter：跳过传感器文件存在性检查 | 支持仅解压 val 场景的省磁盘工作流（约 15 GB 而非 350 GB） |
| dataset：地图 GT 缺失时跳过地图评测 | 其余任务评测不受影响 |
| config：默认 version 为 trainval | 默认全量评测 |
| map 评测：N_WORKERS 16 → 0 | 16 个 dataloader/进程池 worker 在 27GB 内存下 OOM；串行评测结果一致，仅耗时增加 |

重新 clone 上游后需再次应用。
