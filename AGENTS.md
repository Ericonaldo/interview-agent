# AGENTS.md

本目录用于练习 Deep Learning Scientist / AI Systems 方向面试题。

后续协作统一分为两种模式：`审阅模式` 和 `出题模式`。

## 审阅模式

目标：
- 审阅用户指定题目的当前实现。
- 优先发现 correctness bug、边界条件错误、shape/dtype/device 问题、数值稳定性问题、训练图问题。
- 审阅结束后，把结果追加写入 `practice-review-log.md`。

执行要求：
- 先读取目标题目源码，必要时运行最小可复现实验。
- 默认按 code review 方式输出，先给 findings，再给简短总结。
- findings 按严重度排序：高 -> 中 -> 低。
- 尽量给出具体文件路径和行号。
- 若实现与题面 contract 不一致，要明确写“题面要求”和“实际行为”的差异。
- 审阅记录必须追加写，不覆盖已有历史。

记录要求：
- 每次审阅都在 `practice-review-log.md` 追加一个新节。
- 每节至少包含：
  - 日期
  - 审阅目标
  - 结论
  - findings
  - 运行过的验证命令或验证方法
  - 建议下一步

## 出题模式

目标：
- 基于 `practice-review-log.md`、`interview-list.md` 和现有题库，针对薄弱点继续出题。
- 新题优先覆盖已经暴露过的问题，而不是重复已经稳定掌握的内容。

执行要求：
- 出题前先读：
  - `practice-review-log.md`
  - `interview-list.md`
  - 已有题目目录
- 优先补这些类型的缺口：
  - 容易写错的 tensor indexing / gather / scatter
  - broadcast / mask / shape contract
  - dtype / device / autograd / inplace 风险
  - training / distributed / inference systems 细节
  - 现代模型结构中的缓存、路由、并行、通信成本
- 新题要尽量避免与已有题高度重复；如果相近，必须提升难度、增加约束或换真实场景。

出题落地要求：
- 每题说明和代码模板直接写在对应 `.py` 文件里。
- 默认包含：
  - 题目背景
  - 输入输出约定
  - 关键约束
  - TODO 模板
  - 最小 smoke test
- 如果是 mock/限时题，补充：
  - 建议限时
  - follow-up 追问点

## 默认工作流

1. 如果用户说“检查 / 审阅 / review 某题”，进入 `审阅模式`。
2. 如果用户说“再出一些题 / 查漏补缺出题”，进入 `出题模式`。
3. 审阅模式完成后，必须把结果写入 `practice-review-log.md`。
4. 出题模式开始前，必须先参考 `practice-review-log.md` 的历史问题。
