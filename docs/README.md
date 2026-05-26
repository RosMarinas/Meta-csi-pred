# Docs Guide

当前分支以 `Phase 2` 为主线，`docs/` 目录按阶段拆分，避免 `Phase 1` 的设计与诊断结论混入当前研究设计。

## Active Source Of Truth

- `docs/phase2/maml-useful-task-discovery.md`
  - `Phase 2` 主设计文档。
  - 当前关于 “什么样的任务适合 MAML、如何筛选任务、为什么先做 synthetic probe” 的讨论与后续细化，都应先以这份文档为准。

## Phase 1 Archive

- `docs/phase1/`
  - `Phase 1` 的设计、实现计划、toy synthetic 说明与诊断文档。
  - 这些文档保留为背景证据和历史记录，不再作为当前分支的主设计入口。

## Experiment Evidence

- `report/phase1/`
  - `Phase 1` 的实验结果、分析与验证报告归档。
  - `Phase 2` 会引用其中的结果作为历史证据，但不会把这些报告直接当作新的设计前提。

## Usage Rule

- 若 `docs/phase2/` 与 `docs/phase1/` 存在表述冲突，以 `docs/phase2/` 为当前分支 source of truth。
- 若 `docs/phase2/` 尚未覆盖某个实现细节，可回看 `docs/phase1/` 和 `report/`，但需要显式判断该结论是否仍然适用。
