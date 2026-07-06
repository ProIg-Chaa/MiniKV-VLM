# MiniKV-VLM 实验接手手册

这个文件用于保证不依赖聊天上下文，也能复现实验、检查日志、继续推进。

## 1. 基本路径

- 项目根目录：`/share/home/wangzixu/liudinghao/gushuo/proj/MiniKV-VLM`
- vLLM 冻结源码：`/share/home/wangzixu/liudinghao/gushuo/proj/vllm`
- vLLM 冻结 commit：`17e787a7792bacb22c7cdbf49d884317c2e9d3b5`
- Python 环境：`/share/home/wangzixu/miniconda3/envs/qwen-vl`
- 基准模型：`/share/home/wangzixu/liudinghao/gushuo/models/Qwen2.5-VL-7B-Instruct`
- 第一批 workload：`data/workloads_capped_8k`
- 实验输出：`output/experiments/<timestamp>/text_vlm_baseline`

## 2. 进入计算节点

不要直接 SSH 到计算节点。先进入登录节点，再用 Slurm 进入已分配节点：

```bash
ssh -tt super-mu01 "srun --jobid=26576 --overlap -w gpu11 --pty bash"
```

进入后：

```bash
cd /share/home/wangzixu/liudinghao/gushuo/proj/MiniKV-VLM
source /share/home/wangzixu/miniconda3/etc/profile.d/conda.sh
conda activate /share/home/wangzixu/miniconda3/envs/qwen-vl
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
```

## 3. 确认 vLLM 来源

第一批正式实验应使用冻结源码树：

```bash
cd /share/home/wangzixu/liudinghao/gushuo/proj/vllm
git rev-parse HEAD
git status --short
```

期望 commit：

```text
17e787a7792bacb22c7cdbf49d884317c2e9d3b5
```

确认 Python import path：

```bash
python - <<'PY'
import vllm
print(vllm.__version__)
print(vllm.__file__)
PY
```

如果仍然指向 site-packages，而不是 `/proj/vllm`，需要先切换到源码运行方式。
当前 benchmark runner 会自动把已安装 wheel 中的编译扩展和缺失 runtime 子包以 symlink 形式补到 `/proj/vllm/vllm/`，从而让 Python 代码优先来自冻结源码树。

## 4. 运行 smoke 实验

```bash
cd /share/home/wangzixu/liudinghao/gushuo/proj/MiniKV-VLM
python scripts/run_text_vlm_baseline.py --smoke --enforce-eager
```

输出目录会写入：

```text
output/latest_text_vlm_baseline_dir.txt
```

检查：

```bash
RUN=$(cat output/latest_text_vlm_baseline_dir.txt)
tail -50 "$RUN/server.log"
cat "$RUN/summary.json"
find "$RUN/traces" -type f -maxdepth 1 -print
```

## 5. 运行完整固定并发矩阵

```bash
cd /share/home/wangzixu/liudinghao/gushuo/proj/MiniKV-VLM
python scripts/run_text_vlm_baseline.py
```

默认矩阵：

- text-only
- VLM-only
- mixed 1000:200
- mixed 80:20
- mixed 50:50
- concurrency = 1, 2, 4, 8

## 6. 结果怎么看

核心文件：

- `summary.json`：所有 run 的机器可读汇总
- `report.md`：矩阵视图
- `traces/*.client.jsonl`：client 侧逐请求 trace
- `traces/server_requests.jsonl`：vLLM 内部逐请求 trace
- `metrics/*.gpu.jsonl`：GPU 采样

主要判断：

- 哪类请求快：看 isolated text vs isolated VLM 的 TTFT/E2E p50/p95/p99。
- 慢在 TTFT 还是 ITL：看 client trace 的 `ttft` 和 `itl_mean`。
- 慢在 queueing 还是 prefill：看 server trace 的 `queued_time` 和 `prefill_time`。
- text 是否被 VLM 拖慢：比较 mixed text 与 isolated text 同并发指标。
- VLM 是否被 text 饿死：比较 mixed VLM 与 isolated VLM 的 queue p95/p99 和 timeout。
- throughput 是否牺牲 tail latency：比较 concurrency 提升时吞吐与 p95/p99 的变化。

## 7. 常见问题

- 本地请求 vLLM 时不要走代理，必要时使用 `curl --noproxy '*'`。
- 如果图片路径缺失，先检查 `data/workloads/images/visionarena/`。
- 如果 server trace 为空，确认环境变量 `MINIKV_VLLM_SERVER_TRACE_PATH` 是否由 runner 设置。
- 如果 server 启动失败，优先看 `server.log` 里的模型加载、显存和 vLLM import path。
