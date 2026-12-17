# Sharing-bike-Analysis

基于 [UCI Bike Sharing](https://doi.org/10.24432/C5W894) 的小时记录，比较散客与注册用户的用车规律、租赁次数和高需求时段。

下载或克隆完整仓库后，用浏览器打开 [成员 C 的单车需求原型](成员C/单车需求.html)。原型会读取 [成员 A 的探索分析](成员A/results/探索分析.html) 和图表，请保留两个目录的相对位置。

## 全组分支约定

所有成员（含管理员）都在各自分支上提交，通过 Pull Request（PR）合并到 `main`。GitHub 保护 `main`，禁止直接推送、强推和删除。当前不强制他人审批。修改共享数据字段或路径时，请在 PR 里说明受影响的模块并请对应成员复核。

| 成员 | 开发分支 | 工作范围 |
| --- | --- | --- |
| A | `member-a` | [数据清洗与可视化](成员A/README.md) |
| B | `member-b` | 计数回归、诊断与系数对比 |
| C | `member-c` | [逻辑回归与交互原型](成员C/README.md) |

## 提交一次改动

以下以 C 为例。A、B 请将分支名和目录换成自己的。开始前确认工作区干净，已有未提交改动时先妥善保存。

1. 在仓库根目录同步自己的分支和最新主线。首次切换时 Git 会根据同名远程分支创建本地分支。

   ```sh
   git fetch origin
   git switch member-c
   git pull --ff-only origin member-c
   git merge origin/main
   ```

2. 完成修改并验证。若改动涉及清洗表或原型，进入 `成员C` 目录运行 `node code/check.cjs`，核对网页与测试集预测。回到仓库根目录后，只暂存本次相关文件。

   ```sh
   git add -- 成员C
   git diff --cached --stat
   git commit -m "说明本次改动"
   git push -u origin member-c
   ```

3. 在 [GitHub 新建 PR](https://github.com/1608472939/Sharing-bike-Analysis/compare)，选择 `base: main` 和自己的 `compare` 分支，核对文件列表，填写验证结果。同一任务的后续提交推送到原分支，已有 PR 会同步更新。
4. 有冲突时在个人分支合并最新的 `origin/main`，解决冲突并重新验证后推送。确认 PR 内容后选择 **Create a merge commit** 合并，保留个人分支供下次使用。
