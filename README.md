# astrbot_plugin_douyin_watch

> [!IMPORTANT]
> **项目已升级更名为多平台统一版本 👉 [`astrbot_plugin_video_watch`](https://github.com/mofei-114/astrbot_plugin_video_watch)**
>
> 新仓库在完整保留本插件全部抖音能力（含自动迁移旧配置与观看缓存）的基础上，新增 **哔哩哔哩（B 站）双平台看片与免浏览器纯 HTTP 私信适配器**、**内置 AstrBot「视频观看中心」零代码可视化配置面板** 及 **QQ × 抖音 × B 站三端自由分享矩阵**。新用户与升级用户均推荐直接安装 **[mofei-114/astrbot_plugin_video_watch](https://github.com/mofei-114/astrbot_plugin_video_watch)**；本仓库仅保留历史归档。

> 面向 AstrBot 的抖音视频/图文多模态理解、原生抖音私信平台适配器与 QQ / 抖音跨端陪伴分享插件。

[![AstrBot](https://img.shields.io/badge/AstrBot-%3E%3D4.27.2-blue)](https://github.com/AstrBotDevs/AstrBot)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)

---

## 核心特性

1. **零 Cookie 极速看片与全格式识别**
   - 自动提取 QQ 与抖音私信中的抖音短链（`v.douyin.com`）、长链（`/video/`、`/note/`、`?modal_id=`）、分享文案口令、QQ 小程序 JSON 卡片以及抖音站内转发的视频/图文卡片。
   - 纯 HTTP 拉取无水印低码率视频、多图图文与高赞热门评论，内置 SQLite WAL 本地缓存；在对话请求前自动注入已核实的观看结果，无缝覆盖通用网页抓取对抖音返回空白或风控拦截的提示。

2. **四级自适应多模态视频理解**
   - 自动按能力级联降级：
     1. **原生 MP4 直传**（适配支持视频输入的 Gemini 等多模态模型）
     2. **关键帧 + 音频联合理解 / STT 语音转写**
     3. **纯关键帧 JPEG + 元信息 / 热评**
     4. **元信息 + 热门评论兜底**
   - **原生视频流式双层超时防护（v0.2.1）**：原生 MP4 直传默认开启流式接收（`understanding.stream_native_video`），兼顾首字节快速返回与强制流式渠道兼容，配合 **15 秒块间空闲断流**（`stream_chunk_idle_timeout_s`）+ **45 秒总超时**（`understanding_timeout_s` / `reactive.request_timeout_s`）双层防护；遇到中转站不支持视频/音频 MIME、半路断流、thinking token 截断或超时情况自动断连并无感回退，始终输出基于真实画面的摘要，不编造内容。

3. **原生抖音私信平台适配器（`@register_platform_adapter("douyin")`）**
   - 全插件共享唯一 `Patchright` + 系统 Edge/Chrome 隐身进程（独立 `user_data_dir`、串行异步锁、每日闲时静默回收），避免多进程争抢配置目录与内存膨胀。
   - 页内 `imapi` Protobuf 自适应轮询（活跃/空闲动态变频），完整解析文本、引用回复、AES-256-GCM 加密图片以及站内转发视频/图文卡片（自动转成标准链接交给看片管线）。
   - DOM 粘贴 + 回读核验发消息，支持 `/douyin dm_login` 在聊天内远程扫码登录与 `/douyin dm_cookie` 导入 Cookie；支持视频页悬停分享原生视频卡片。

4. **16 种自由组合的 QQ × 抖音跨端分享矩阵**
   - `proactive.qq_share_mode`（`off` / `message_only` / `video_only` / `video_and_message`）与 `proactive.douyin_share_mode`（`off` / `card_only` / `message_only` / `card_and_message`）完全独立配置。
   - 双通道复用同一份 `VideoDigest` 缓存，零重复下载与模型调用；开启 `cross_channel_context_hint` 后，跨端分享语境可自然衔接（例如在抖音发完视频卡片后，QQ 聊天能自然承接「刚在抖音私信把这条视频转给你了」）。

5. **零侵入联动 `astrbot_plugin_private_companion`（「我会永远陪着你」）**
   - 运行时自动发现陪伴插件 V2 管线，通过 `ProactiveContacts`（自定义信息源 `douyin.video`）投递主动分享，自动遵守免打扰时段、每日预算、记忆上下文与人格审查；未安装陪伴插件时可自动切换独立兜底 UMO 模式。
   - 配合 [astrbot_plugin_private_companion PR #1040](https://github.com/menglimi/astrbot_plugin_private_companion/pull/1040) 为陪伴插件新增的原生 `douyin` 平台支持，可直接在抖音私信运行完整陪伴主线，并通过陪伴插件内置的 `PrivateAccountLinks` 实现 QQ ↔ 抖音跨平台共享记忆、近期上下文与关系档案。

6. **AstrBot 原生模型卡片选择器**
   - `_conf_schema.json` 接入 AstrBot 原生 `_special` 卡片选择器（`select_provider` / `select_providers` / `select_provider_stt`），可在 WebUI 插件配置页直接点选主视觉模型、有序回退模型列表与语音转写 STT 模型。

---

## 环境要求与安装

### 环境要求

- **AstrBot**：`>= 4.27.2`（推荐 `4.29+`）
- **Python**：`>= 3.10`
- **FFmpeg / ffprobe**：建议安装并加入系统 `PATH`，用于关键帧与音频抽取（缺失时自动降级到纯元信息/图文路径）
- **可选浏览器后端**（用于自主刷流、关键词搜索、抖音私信与原生卡片分享）：
  - 安装 `patchright>=1.50.0`
  - 使用本机已安装的 **Microsoft Edge**（默认 `channel: msedge`）或 **Google Chrome**（`channel: chrome`），**无需执行 `patchright install chromium`**

### 安装方式

1. **AstrBot WebUI 从 Git 安装（推荐）**
   - 打开 AstrBot WebUI → **插件管理** → **安装插件** → 选择 **从 Git 安装**，填入仓库地址：
     ```text
     https://github.com/mofei-114/astrbot_plugin_douyin_watch
     ```
2. **手动安装**
   ```bash
   cd <AstrBot根目录>/data/plugins
   git clone https://github.com/mofei-114/astrbot_plugin_douyin_watch.git
   pip install -r astrbot_plugin_douyin_watch/requirements.txt
   ```
3. 重载或重启 AstrBot，发送 `/douyin selftest` 验证 HTTP 通道、FFmpeg、视觉模型、共享浏览器与陪伴桥接状态。

---

## 快速上手配置

### 1. 基础看片配置（无需登录、零 Cookie）

在 AstrBot WebUI 插件配置页完成以下关键项即可使用被动看片、`/douyin watch` 与 LLM 工具：

- `understanding.vision_provider_id`：通过卡片选择器指定支持视觉或原生视频的主模型（留空自动选择可用视觉模型）
- `understanding.fallback_provider_ids`：按顺序添加备用视觉/对话模型
- `understanding.stt_provider_id`（可选）：关键帧降级时的语音转写 STT 模型
- `understanding.stream_native_video` / `stream_chunk_idle_timeout_s` / `understanding_timeout_s`：默认开启原生视频流式接收与双层超时保护（15 秒块间空闲断流 + 45 秒总超时，匹配 `reactive.request_timeout_s: 45`）
- `reactive.enable` & `reactive.auto_inject_on_link`：默认开启，发送抖音链接即可自动观看并注入对话

### 2. 启用抖音私信平台适配器（可选）

1. 准备一个**抖音专用小号**，并与自己的大号互相关注。
2. 在插件配置 `dm.watched_conversations` 中填入允许响应的互关好友精确昵称（白名单机制，不扫描陌生人）。
3. 在聊天中发送 `/douyin dm_login`（管理员权限），使用**专用小号**抖音 App 扫描发来的二维码完成登录（或通过私聊 `/douyin dm_cookie <Cookie>` 导入）。
4. 在 AstrBot **平台管理**中新增平台实例，类型选择 **`douyin`（抖音私信）** 并启用。
5. 如需与「我会永远陪着你」联动抖音私信陪伴与 QQ ↔ 抖音跨端共享记忆，请确保 `astrbot_plugin_private_companion` 包含 [PR #1040](https://github.com/menglimi/astrbot_plugin_private_companion/pull/1040)，并在陪伴小屋「关系与权限 → 关联账号」中关联 QQ 与抖音私聊目标。

### 3. 跨端分享矩阵常用组合

| 使用场景 | `qq_share_mode` | `douyin_share_mode` | 实际效果 |
| --- | --- | --- | --- |
| 仅在 QQ 聊刷到的视频（默认） | `message_only` | `off` | QQ 发送陪伴文案 + 链接 |
| QQ 直接发原视频并配吐槽 | `video_and_message` | `off` | QQ 发 MP4/图文 + 陪伴文案 |
| 抖音私信发原生卡片，QQ 顺带提一嘴 | `message_only` | `card_only` | 抖音悬停发原生卡片，QQ 带跨端语境提示自然提及 |
| 全程在抖音私信原生互动 | `off` | `card_and_message` | 抖音发原生视频卡片 + 私信陪伴评价 |

> 后台定时自主刷片（`proactive.auto_browse_enabled`）默认关闭，建议先通过 `/douyin selftest` 和 `/douyin share <链接>` 演练确认效果后再开启。

---

## 指令与 LLM 工具

### `/douyin` 指令速查

| 指令 | 权限 | 说明 |
| --- | --- | --- |
| `/douyin watch <链接或作品ID>` | 所有用户 | 手动观看并输出视频/图文多模态解读摘要 |
| `/douyin hot [条数]` | 所有用户 | 纯 HTTP 拉取当前抖音实时热榜（1~30 条） |
| `/douyin browse [关键词]` | 所有用户 | 手动执行一次自主刷片发现（可选指定搜索词） |
| `/douyin share <链接或关键词> [all\|qq\|douyin]` | 管理员 | 按跨端分享矩阵手动测试推送（可限定通道） |
| `/douyin dm_login` | 管理员 | 截取登录二维码并发送到当前聊天远程扫码登录 |
| `/douyin dm_cookie <Cookie>` | 管理员 | 导入 DevTools JSON 数组或 `k=v;` Cookie（不回显敏感值） |
| `/douyin dm_status` | 所有用户 | 查看抖音私信登录态、白名单、共享浏览器与分享矩阵状态 |
| `/douyin selftest` | 所有用户 | 运行全链路非破坏性自检 |
| `/douyin status` | 所有用户 | 查看今日观看/分享计数、熔断器与陪伴联动状态 |
| `/douyin reset_breaker` | 管理员 | 人工完成验证后手动解除验证码/登录墙熔断冷却 |

### 对话工具（LLM Tools）

- `douyin_watch(url, depth="standard")`：观看并解读指定抖音链接、分享文案或作品 ID
- `douyin_hot(limit=10)`：获取当前抖音实时热榜话题
- `douyin_browse(keyword="", limit=5)`：通过共享浏览器拉取推荐流或关键词搜索候选列表（受熔断保护）
- `douyin_selftest()`：运行全链路非破坏性健康自检

---

## 安全边界、合规与风险提示

- **默认只读、安全优先**：插件不提供也不执行自动点赞、自动评论、自动关注等互动脚本；后台自主刷片默认关闭（`auto_browse_enabled: false`），所有配额与最小请求间隔均受内置策略约束。
- **绝不绕过验证码与反爬挑战**：一旦检测到验证码、滑块或强制登录墙，立即中止操作并触发熔断冷却，需由管理员人工核验后执行 `/douyin reset_breaker` 恢复。
- **专号隔离与最小权限**：抖音私信功能强烈建议使用**专用小号**与本人互关，并在 `dm.watched_conversations` 严格限定白名单好友；执行 `/douyin dm_cookie` 时请务必在私聊中发送，切勿在群聊粘贴 Cookie。
- **免责声明**：本项目仅供个人学习研究与个人陪伴辅助使用，请严格遵守抖音平台服务条款及相关法律法规；因滥用或违规操作产生的账号风控与法律责任由使用者自行承担。

---

## 开发测试

```bash
pip install httpx aiosqlite Pillow cryptography pytest pytest-asyncio
pytest -p no:cacheprovider -v tests/
```

---

## 开源协议与致谢

本项目基于 [MIT License](./LICENSE) 开源。

开发过程中参考了以下优秀开源社区项目的设计思路与接口研究，特此致谢：

- `parse-video-py`
- `Douyin_TikTok_Download_API`
- `patchright-python`
- `astrbot_plugin_bili_learn`
- `astrbot_plugin_douyinchat`
- `douyin-chat-export`
- `dsh-douyin-bridge`
- `douyin-video-read`
