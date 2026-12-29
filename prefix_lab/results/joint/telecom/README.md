# Telecom 官方源文件与转换说明

目录来自 [Sierra 的 τ²-bench](https://github.com/sierra-research/tau2-bench/tree/9daa383b5fe51615248e320759c86a9e100ba5fa)，固定提交 `9daa383b5fe51615248e320759c86a9e100ba5fa`。保留该版本的 [MIT 许可](source/LICENSE)。[catalog.json](catalog.json) 中的 `sources` 记录每个原始文件的地址、大小及 SHA-256。

- [官方默认环境](https://github.com/sierra-research/tau2-bench/blob/9daa383b5fe51615248e320759c86a9e100ba5fa/src/tau2/domains/telecom/environment.py) 使用 `solo_mode=False`、`policy_type="manual"` 及默认地区。按该环境的标签与换行拼接完整[业务规则](source/main_policy.md)与[技术支持手册](source/tech_support_manual.md)。两份文档的 UTF-8 字节各自保持完整，含用户设备操作说明。备选 workflow 和 solo 文本属于不同环境设置，不混入这份目录。
- [客服类](source/tools.py)上带 `@is_tool` 的 13 个方法包含 6 个读、6 个写、1 个通用移交。用户侧设备动作与未装饰的辅助函数不加入客服可调用集合。`schemas` 由本地脚本静态读出方法名、类型、默认值和文档参数，参考[官方转换器](source/tool.py)用 Pydantic 2 生成 OpenAI 形式。多行描述保留首句和正文。这里没有运行下载的程序，亦未断言生成 JSON 和官方运行时的格式逐字相同。
- `examples` 留空。对本目录的性能测量不能视为 τ²-bench 双方交互任务成绩。
- 在本机 Qwen tokenizer 上，主规则 1,317 个 token、手册 3,870 个、按官方格式包装后 5,204 个。按函数名字典序并用紧凑 JSON 行拼接的工具为 1,406 个。两者以单换行相连为 6,610 个，实际实验前缀还需计入模板和域名限定。

在项目根目录用 `python -B prefix_lab/joint_telecom.py --verify` 离线重建并比对目录。仅需本项目分词器及 Pydantic 2。去掉 `--verify` 可从当前目录的源文件重新生成。`python -B prefix_lab/test_joint_telecom.py` 另核查字节保真、工具清单与参数类型。
