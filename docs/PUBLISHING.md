# 发布到 GitHub

源码包包含训练脚本、配置、依赖清单、测试和说明。GitHub 仓库还随附 `weights/` 中的 DINOv3 预训练骨干与 Meta 许可证。数据、训练结果 `runs/`、下载的第三方 wheel 和运行日志保存在本地。

根目录的 `.sh` 是 Bash 入口。`setup.sh` 装环境，`run.sh` 分发训练、回放等命令，`env.sh` 供其他入口载入项目环境。`scripts/` 放 Python 实现，`configs/` 放公开预设，`docs/` 和 `tests/` 分别放说明与测试。本机实验配置可放进 `configs/local/`，Git 和源码打包器都忽略这个目录。

## 创建可审查的源码包

```bash
source env.sh
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/export_release.py --check-only
.venv/bin/python scripts/export_release.py
```

产物位于 `dist/`，ZIP/TAR.GZ 中包含文件级 SHA256 manifest，外部另有压缩包校验和。重新生成使用 `--force`。打包器会拒绝用户 home 绝对路径、符号链接和非白名单文件。

## 建立仓库

项目发布仓库为 `liuty1028/act_rml63`。首次建立本地 Git 仓库时可执行：

```bash
git init -b main
git add README.md LICENSE THIRD_PARTY.md requirements.txt requirements.lock.txt \
  .gitignore .gitattributes .python-version .github configs docs scripts tests \
  setup.sh env.sh run.sh train.sh evaluate.sh benchmark.sh weights
git diff --cached --stat
git commit -m "Prepare reproducible LeRobot ACT training project"
git remote add origin https://github.com/liuty1028/act_rml63.git
git push -u origin main
```

如果项目已是 Git 仓库，沿用现有仓库和分支；远程已有提交时应先同步历史。打包脚本只生成本地源码包，不自动推送远程仓库。

在另一台电脑克隆后，按 [新电脑训练 M8](../README.md#在新电脑上训练-m8) 准备环境和数据。

`.github/workflows/checks.yml` 使用 CPU 依赖执行单元测试与发布白名单检查，不运行 CUDA 训练。GPU环境与短训练检查需在具有 NVIDIA GPU 的机器上执行。
