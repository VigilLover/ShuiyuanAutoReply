# 小狼年度总结

在水源论坛发帖或回复时输入 `@wolf_lumine 【年度总结】`。默认查询上海时间当年，也可输入
`@wolf_lumine 【年度总结】2026`。仅查询触发帖作者，图片会公开回复到原帖。
帮助、rua、清除历史优先于年度总结，年度总结优先于普通聊天。非法年份会收到文字提示。

## 统计范围

- 以运行开始时间划分上海自然年。仅统计当前 bot 和 persona 下的论坛成功运行，
  必须有同轮已完成的助手消息。网页和 API 不参与统计、导出或核对。
- 接受聊天和早期缺少 handler 的记录。接受事件或开始事件中任何明确的非聊天值都会排除该轮。
  清除上下文不会清除往年统计。年度总结不读写聊天会话，不调用模型、工具或长期记忆。
- 优先按触发者 ID 匹配。缺少 ID 时按用户名忽略大小写匹配。按原帖去重，优先最近完成的成功运行。
  主表缺少身份时可以使用同帖归档身份。线上不解析历史提示词。
- 统计版本 1 去除签名、HTML 注释、空白和论坛上传图片标记。每次正文嵌入
  `![图](upload://...)` 计一张。代码、转义示例和外链不计图片。
- 高峰取相邻两小时，允许跨午夜。单日显示高峰小时。话题按次数降序、最近互动降序、ID 升序取前三。
  无互动时返回欢迎卡。生成的 PNG 位于状态目录的 artifacts 下，绑定本次运行和会话。

## 部署和字体

参照[部署流程](cicd.md)备份后执行现有 `shuiyuan-ops db migrate` 任务。
远程保持 `auto_migrate=false`。增量表和索引可重复创建，SQLite 版本保持 2。
回滚保留归档表。缺表时先检查迁移日志。

Docker runtime 安装 fonts-noto-cjk。其他环境需提供 Noto Sans CJK SC 的 Regular 和 Bold，
可通过 `SHUIYUAN_ANNUAL_FONT_REGULAR` 和 `SHUIYUAN_ANNUAL_FONT_BOLD` 指定字体文件。
默认在 `/usr/share/fonts/opentype/noto/` 加载 NotoSansCJK-Regular.ttc 和 NotoSansCJK-Bold.ttc。
留空 `SHUIYUAN_ANNUAL_FONT_INDEX` 会自动查找简体中文索引。无法确认字体时返回制作失败提示。
20 张透明表情随 wheel 分发。检查运行事件 annual_recap.aggregated、rendered、uploaded 和 failed 可定位失败阶段。

## 一次性归档

导出按上海时间左闭右开，源库以只读方式打开，无须升级旧库。仅离线导出会读取早期首条系统提示中的目标身份。
以下示例的 53 条为指定历史批次的预期值。输出文件须不存在。

```bash
uv run shuiyuan-ops annual-recap export --db "$HOME/.shuiyuan-auto-reply/state.sqlite3" \
  --bot wolf_lumine --persona wolf_lumine --from 2026-08-17 --until 2026-09-06 \
  --output "$HOME/annual-recap-2026.jsonl" --expect-count 53
shasum -a 256 "$HOME/annual-recap-2026.jsonl"
```

JSONL 只包含版本、帖子、机器人、身份、话题、时间及字数和图片数。文件权限为 0600，
请通过受控通道传输并核对摘要，不要提交到 Git。导入只接受可信的论坛导出文件。
按现有部署环境传入全局配置参数。也可显式传入子命令参数 `--db` 选择已迁移的 SQLite 库。

```bash
shuiyuan-ops --config /etc/shuiyuan/deployment.toml --profile remote annual-recap import \
  --input /tmp/annual-recap-2026.jsonl --dry-run --expect-count 53
shuiyuan-ops --config /etc/shuiyuan/deployment.toml --profile remote annual-recap import \
  --input /tmp/annual-recap-2026.jsonl --expect-count 53
shuiyuan-ops --config /etc/shuiyuan/deployment.toml --profile remote annual-recap check \
  --year 2026 --bot wolf_lumine --persona wolf_lumine
```

预检不写库。校验失败或同帖内容冲突时整批拒绝，检查报错中的行号或帖子编号。
重复导入应显示新增 0 条。核对 total 等于 live 加 archive 减 overlap 后清理传输文件。
