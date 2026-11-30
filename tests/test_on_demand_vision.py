"""按需多模态识图（合并转发/引用转发原图直传 + 近期上下文按需回捞）回归测试。"""

import types
import pytest

from astrbot.core.message.components import Forward, Image, Plain, Reply

from data.plugins.astrbot_plugin_group_chat_plus.utils.forward_media import (
    ForwardMediaPolicy,
    ForwardMediaProcessor,
)
from data.plugins.astrbot_plugin_group_chat_plus.utils.image_handler import (
    ImageHandler,
)
from data.plugins.astrbot_plugin_group_chat_plus.utils.message_cache_manager import (
    MessageCacheManager,
)
from data.plugins.astrbot_plugin_group_chat_plus.utils.recent_image_window import (
    RecentImageWindow,
)


class _FakeClock:
    def __init__(self, initial: float = 1000.0):
        self.now = initial

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _DummyBot:
    def __init__(self, handlers):
        self._handlers = handlers

    async def call_action(self, action: str, **params):
        fn = self._handlers.get(action)
        if fn is None:
            raise RuntimeError(f"Unsupported action: {action}")
        return await fn(**params)


class _DummyEvent:
    def __init__(
        self,
        chain,
        message_id: str = "101",
        sender_id: str = "20001",
        sender_name: str = "Alice",
        session: str = "napcat:GroupMessage:88888",
        bot=None,
    ):
        self.unified_msg_origin = session
        self.session_id = session
        self.bot = bot
        self._sender_id = sender_id
        self._sender_name = sender_name
        self._extras = {}
        self.message_obj = types.SimpleNamespace(
            message=list(chain),
            message_id=message_id,
            message_str="",
            timestamp=1700000000,
        )
        self.message_str = ""

    def get_sender_id(self) -> str:
        return self._sender_id

    def get_sender_name(self) -> str:
        return self._sender_name

    def get_self_id(self) -> str:
        return "99999"

    def get_message_outline(self) -> str:
        return self.message_str

    def set_extra(self, key: str, value) -> None:
        self._extras[key] = value

    def get_extra(self, key: str, default=None):
        return self._extras.get(key, default)


@pytest.mark.asyncio
async def test_quoted_forward_direct_multimodal_collects_urls_without_llm(monkeypatch):
    """引用合并转发在 provider_id 为空时应零模型调用提取内嵌图片并交由 ImageHandler 转路径。"""
    get_msg_calls = 0

    async def handle_get_msg(**params):
        nonlocal get_msg_calls
        get_msg_calls += 1
        return {
            "data": {
                "time": 1700000010,
                "sender": {"nickname": "Bob", "user_id": "20002"},
                "message": [{"type": "forward", "data": {"id": "fwd_900"}}],
            }
        }

    async def handle_get_forward_msg(**params):
        return {
            "data": {
                "messages": [
                    {
                        "sender": {"nickname": "Carol", "user_id": "20003"},
                        "time": 1700000005,
                        "content": [
                            {"type": "text", "data": {"text": "看看报错截图"}},
                            {
                                "type": "image",
                                "data": {"url": "https://img.example.com/err1.png"},
                            },
                            {
                                "type": "image",
                                "data": {"file": "/etc/passwd"},
                            },
                        ],
                    }
                ]
            }
        }

    bot = _DummyBot(
        {"get_msg": handle_get_msg, "get_forward_msg": handle_get_forward_msg}
    )
    reply = Reply(id="555")
    reply.sender_id = "20002"
    reply.sender_nickname = "Bob"
    event = _DummyEvent(
        chain=[reply, Plain(text="帮我分析转发里的图")],
        message_id="556",
        bot=bot,
    )

    processor = ForwardMediaProcessor()
    policy = ForwardMediaPolicy(provider_id="", prompt="unused", max_images=5)

    # 1. 未触发回复且未命中缓存时，fetch_uncached_quotes=False 不应发起远程 get_msg
    await processor.prepare(event, policy, describe=None, fetch_uncached_quotes=False)
    assert get_msg_calls == 0

    # 2. 进入回复流程后按需展开引用合并转发（二次调用应幂等不重复请求）
    await processor.prepare(event, policy, describe=None, fetch_uncached_quotes=True)
    await processor.prepare(event, policy, describe=None, fetch_uncached_quotes=True)
    assert get_msg_calls == 1
    assert event.get_extra("_gcp_forward_image_urls") == [
        "https://img.example.com/err1.png"
    ]
    # 引用别人的转发不应记入当前消息自身新发图片
    assert event.get_extra("_gcp_forward_own_image_urls", []) == []

    # 3. 验证 ImageHandler 在多模态模式下按需将该转发图片提取进 image_urls
    converted_urls = []

    async def fake_convert(self):
        converted_urls.append(self.file)
        return "/tmp/downloaded_err1.png"

    monkeypatch.setattr(Image, "convert_to_file_path", fake_convert)

    ok, text, urls, retained = await ImageHandler.process_message_images(
        event=event,
        context=None,
        enable_image_processing=True,
        image_to_text_scope="all",
        image_to_text_provider_id="",
        image_to_text_prompt="",
        is_at_message=True,
        has_trigger_keyword=False,
        max_images_per_message=5,
        self_id="99999",
    )
    assert ok is True
    assert retained is True
    assert urls == ["/tmp/downloaded_err1.png"]
    assert "看看报错截图" in text
    assert "[图片]" in text
    await processor.close()


@pytest.mark.asyncio
async def test_recent_image_window_lazy_followup_and_anti_waste(monkeypatch):
    """验证近期图片窗口平时零下载，仅在同人连发追问或跨人视觉指代时按需提取原图。"""
    clock = _FakeClock()
    window = RecentImageWindow(clock=clock)
    chat_key = "napcat_group_88888"

    convert_calls = 0

    async def fake_convert(self):
        nonlocal convert_calls
        convert_calls += 1
        fname = (self.file or "img.png").rsplit("/", 1)[-1]
        return f"/tmp/{fname}"

    monkeypatch.setattr(Image, "convert_to_file_path", fake_convert)

    img1 = Image.fromURL("https://img.example.com/alice_1.png")
    ev1 = _DummyEvent(
        chain=[img1], message_id="m1", sender_id="u_alice", sender_name="Alice"
    )

    # 平时收到群图：仅记录内存引用，绝不提前下载
    recorded = window.record_from_event(ev1, chat_key, group_seq=10)
    assert recorded == 1
    assert convert_calls == 0

    # 场景 A：群友 B 普通 @bot 问无关问题 -> 不挂载 Alice 的图（0 下载、0 浪费）
    clock.advance(5)
    sel_unrelated_other = window.select_for_followup(
        chat_key=chat_key,
        sender_id="u_bob",
        current_seq=11,
        message_text="明天天气怎么样",
        is_explicit_trigger=True,
    )
    assert sel_unrelated_other == []
    assert convert_calls == 0

    # 场景 B：Alice 自己紧接着 @bot "这怎么解决"（哪怕没写“图”字） -> 首次同人追问命中！
    clock.advance(5)
    sel_alice_first = window.select_for_followup(
        chat_key=chat_key,
        sender_id="u_alice",
        current_seq=12,
        message_text="这怎么解决",
        is_explicit_trigger=True,
    )
    assert len(sel_alice_first) == 1
    urls, hint = await window.resolve_selected_images(sel_alice_first, max_images=3)
    assert urls == ["/tmp/alice_1.png"]
    assert "Alice(ID:u_alice)" in hint
    assert convert_calls == 1

    # 场景 C：Alice 问完图后，又 @bot 问无关纯文字 "帮我搜一下新闻" -> 已消费过且无视觉指代，不再重复挂旧图！
    clock.advance(10)
    sel_alice_topic_switch = window.select_for_followup(
        chat_key=chat_key,
        sender_id="u_alice",
        current_seq=13,
        message_text="帮我搜一下今天的新闻",
        is_explicit_trigger=True,
    )
    assert sel_alice_topic_switch == []

    # 场景 D：Alice 继续追问图内细节 "@bot 那右上角那个图标呢"（含视觉局部词“右上”） -> 允许再次挂载！
    clock.advance(5)
    sel_alice_detail = window.select_for_followup(
        chat_key=chat_key,
        sender_id="u_alice",
        current_seq=14,
        message_text="那右上角那个图标是什么意思",
        is_explicit_trigger=True,
    )
    assert len(sel_alice_detail) == 1

    # 场景 E：群友 Bob 不点引用直接问 "@bot 楼上那张图是啥软件" -> 跨人明确视觉指代命中！
    clock.advance(5)
    sel_bob_visual = window.select_for_followup(
        chat_key=chat_key,
        sender_id="u_bob",
        current_seq=15,
        message_text="楼上那张图是啥软件",
        is_explicit_trigger=True,
    )
    assert len(sel_bob_visual) == 1

    # 场景 F：超过 180 秒窗口后 -> 不再回捞旧图
    clock.advance(200)
    sel_expired = window.select_for_followup(
        chat_key=chat_key,
        sender_id="u_alice",
        current_seq=16,
        message_text="我刚发的图呢",
        is_explicit_trigger=True,
        max_seconds=180.0,
    )
    assert sel_expired == []


def test_message_cache_manager_preserves_placeholder_only_in_multimodal_mode():
    """验证多模态模式下纯图片消息保留 [图片] 时间线锚点，同时清空缓存 image_urls 防污染。"""
    msg = {
        "role": "user",
        "content": "[图片]",
        "timestamp": 1700000000.0,
        "message_id": "m1",
        "sender_id": "1001",
        "sender_name": "Tester",
        "image_urls": ["/tmp/should_not_persist_in_global_cache.png"],
    }

    # 默认旧模式：剥离 [图片] 后为空，跳过缓存
    legacy_mgr = MessageCacheManager(preserve_image_placeholder=False)
    assert legacy_mgr.add_to_cache("g1", msg, source="test") == 0

    # 多模态保留占位模式：保留 [图片] 文本锚点，但清空 image_urls
    mm_mgr = MessageCacheManager(preserve_image_placeholder=True)
    assert mm_mgr.add_to_cache("g1", msg, source="test") == 1
    cached = mm_mgr.pending_messages_cache["g1"][0]
    assert cached["content"] == "[图片]"
    assert cached["image_urls"] == []
