"""主动对话钩子闭环管道（utils/proactive_hook_pipeline.py）核心边界验收测试.

覆盖 6 个必测场景：
1. 事故原文（[EMO:neutral] + &&confused&&）全链路清洗与表情包投递；
2. 纯表情回复（仅 &&confused&&）不被空正文拦截，装饰补图且标记 sent_only_media；
3. 私聊独立表情（sender.user_id="system"）通过绑定的 send_by_session 精准发给好友；
4. 多段语音（Plain + Record1 + Record2）按 Record 独立拆分经同一 event.send 发出，
   且第二段语音失败时由真实 TTS 包装器降级为文字而不重发第一段；
5. 插件范围继承与 ppnai 隔离，以及去重拦截/取消时的包装器与临时文件回收；
6. 装饰器清空/stop_event 中止投递、异常残留标签兜底清理、无虚拟事件时恢复 req.prompt。
"""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from astrbot.api.event import MessageChain
from astrbot.api.message_components import Image, Plain, Record
from astrbot.api.platform import MessageType
from astrbot.core.platform.sources.aiocqhttp.aiocqhttp_platform_adapter import (
    AiocqhttpAdapter,
)
from astrbot.core.star.star_handler import EventType

PLUGIN_ROOT = Path(__file__).resolve().parents[1]
if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))

from utils.proactive_hook_pipeline import (  # noqa: E402
    PROACTIVE_TURN_EXTRA_KEY,
    cleanup_proactive_event_state,
    create_bound_virtual_event,
    decorate_and_send_proactive_message,
    resolve_proactive_plugins_name,
    run_proactive_llm_request_hook,
    run_proactive_llm_response_hook,
    split_chain_for_delivery,
    strip_leaked_control_markers,
)


class _FakeAiocqhttpAdapter(AiocqhttpAdapter):
    """无需真实网络的轻量 AiocqhttpAdapter 替身，仅记录 send_by_session 调用."""

    def __init__(self, platform_id: str = "napcat-groupbot", self_id: str = "872754255"):
        self.metadata = SimpleNamespace(id=platform_id, name="aiocqhttp")
        self.self_id = self_id
        self.bot = SimpleNamespace(self_id=self_id)
        self.sent_records: list[tuple[object, list[object]]] = []
        self.fail_predicate = None

    def meta(self):
        return self.metadata

    def get_client(self):
        return self.bot

    async def send_by_session(self, session, message_chain):
        chain = list(getattr(message_chain, "chain", []) or [])
        if self.fail_predicate is not None and self.fail_predicate(session, chain):
            raise RuntimeError("mock_record_send_failed")
        self.sent_records.append((session, chain))


class _FakeContext:
    def __init__(self, adapter=None, plugin_set=None):
        self._insts = [adapter] if adapter is not None else []
        self.platform_manager = SimpleNamespace(
            get_insts=lambda: list(self._insts),
            platform_insts=list(self._insts),
        )
        self._plugin_set = plugin_set if plugin_set is not None else ["*"]
        self.fallback_sent: list[tuple[str, list[object]]] = []

    def get_config(self, umo=None):
        return {"plugin_set": list(self._plugin_set)}

    async def send_message(self, session_str, message_chain):
        self.fallback_sent.append((session_str, list(message_chain.chain)))
        return True


class TestProactiveHookPipeline(unittest.IsolatedAsyncioTestCase):
    async def test_1_incident_text_strips_emo_and_meme_tags_and_attaches_meme(self):
        """场景 1：复现线上事故原文 [EMO:neutral] + &&confused&&."""
        adapter = _FakeAiocqhttpAdapter()
        ctx = _FakeContext(adapter=adapter)
        ve, pid, pname = await create_bound_virtual_event(
            ctx, "napcat-groupbot", "177643627", False, "napcat-groupbot:GroupMessage:177643627"
        )
        self.assertIsNotNone(ve)
        self.assertEqual(pid, "napcat-groupbot")
        self.assertEqual(pname, "aiocqhttp")
        self.assertTrue(ve.get_extra(PROACTIVE_TURN_EXTRA_KEY))

        raw = "[EMO:neutral]地雷系不是算日系穿搭嘛，什么时候成cos圈分支了\n&&confused&&"
        comp_res = SimpleNamespace(completion_text=raw, result_chain=None)
        meme_img = Image.fromFileSystem("/tmp/fake_confused.gif")
        after_calls = 0

        async def fake_call_hook(event, hook_type, *args):
            nonlocal after_calls
            if hook_type == EventType.OnLLMResponseEvent:
                resp = args[0]
                event.set_extra("found_emotions", ["confused"])
                resp.completion_text = resp.completion_text.replace("&&confused&&", "").strip()
                return False
            if hook_type == EventType.OnDecoratingResultEvent:
                res = event.get_result()
                for c in res.chain:
                    if isinstance(c, Plain):
                        c.text = c.text.replace("[EMO:neutral]", "").strip()
                res.chain.append(meme_img)
                return False
            if hook_type == EventType.OnAfterMessageSentEvent:
                after_calls += 1
                return False
            return False

        with patch("astrbot.core.pipeline.context_utils.call_event_hook", side_effect=fake_call_hook):
            resp_out = await run_proactive_llm_response_hook(ve, comp_res)
            self.assertFalse(resp_out.stopped)
            self.assertEqual(resp_out.clean_text, "地雷系不是算日系穿搭嘛，什么时候成cos圈分支了")
            self.assertNotIn("[EMO:", resp_out.clean_text)
            self.assertNotIn("&&", resp_out.clean_text)

            delivery = await decorate_and_send_proactive_message(
                ve, ctx, "napcat-groupbot:GroupMessage:177643627", [Plain(text=resp_out.clean_text)]
            )

        self.assertTrue(delivery.sent)
        self.assertTrue(delivery.sent_any_text)
        self.assertFalse(delivery.sent_only_media)
        self.assertEqual(after_calls, 1)
        self.assertEqual(len(adapter.sent_records), 1)
        session, sent_chain = adapter.sent_records[0]
        self.assertEqual(session.session_id, "177643627")
        self.assertEqual(sent_chain[0].text, "地雷系不是算日系穿搭嘛，什么时候成cos圈分支了")
        self.assertIs(sent_chain[1], meme_img)

    async def test_2_meme_only_reply_not_dropped_and_marked_media_only(self):
        """场景 2：纯表情回复 &&confused&& 经响应钩子后正文为空，但进入装饰成功补图."""
        adapter = _FakeAiocqhttpAdapter()
        ctx = _FakeContext(adapter=adapter)
        ve, _, _ = await create_bound_virtual_event(
            ctx, "napcat-groupbot", "177643627", False, "napcat-groupbot:GroupMessage:177643627"
        )
        comp_res = SimpleNamespace(completion_text="&&confused&&", result_chain=None)
        meme_img = Image.fromFileSystem("/tmp/fake_only.gif")

        async def fake_call_hook(event, hook_type, *args):
            if hook_type == EventType.OnLLMResponseEvent:
                args[0].completion_text = ""
                args[0].result_chain = MessageChain([Plain("")])
                event.set_extra("found_emotions", ["confused"])
                event.set_extra("meme_manager_image_only_reply", True)
            elif hook_type == EventType.OnDecoratingResultEvent:
                event.get_result().chain = [meme_img]
            return False

        with patch("astrbot.core.pipeline.context_utils.call_event_hook", side_effect=fake_call_hook):
            resp_out = await run_proactive_llm_response_hook(ve, comp_res)
            self.assertEqual(resp_out.clean_text, "")
            self.assertTrue(resp_out.has_pending_media)
            delivery = await decorate_and_send_proactive_message(
                ve, ctx, "napcat-groupbot:GroupMessage:177643627", []
            )

        self.assertTrue(delivery.sent)
        self.assertFalse(delivery.sent_any_text)
        self.assertTrue(delivery.sent_only_media)
        self.assertEqual(len(adapter.sent_records), 1)
        self.assertIs(adapter.sent_records[0][1][0], meme_img)

    async def test_3_private_chat_separate_meme_routes_to_friend_not_system(self):
        """场景 3：私聊中 sender.user_id='system'，after_message_sent 发独立表情仍精准发给好友."""
        adapter = _FakeAiocqhttpAdapter()
        ctx = _FakeContext(adapter=adapter)
        ve, _, _ = await create_bound_virtual_event(
            ctx, "napcat-groupbot", "1008611", True, "napcat-groupbot:FriendMessage:1008611"
        )
        self.assertEqual(ve.get_sender_id(), "system")
        extra_img = Image.fromFileSystem("/tmp/private_meme.png")

        async def fake_call_hook(event, hook_type, *args):
            if hook_type == EventType.OnDecoratingResultEvent:
                event.set_extra("meme_manager_pending_images", [extra_img])
            elif hook_type == EventType.OnAfterMessageSentEvent:
                pending = event.get_extra("meme_manager_pending_images") or []
                for img in pending:
                    await event.send(MessageChain([img]))
            return False

        with patch("astrbot.core.pipeline.context_utils.call_event_hook", side_effect=fake_call_hook):
            delivery = await decorate_and_send_proactive_message(
                ve, ctx, "napcat-groupbot:FriendMessage:1008611", [Plain(text="晚安呀")]
            )

        self.assertTrue(delivery.sent)
        self.assertEqual(len(adapter.sent_records), 2)
        for sess, _ in adapter.sent_records:
            self.assertEqual(sess.message_type, MessageType.FRIEND_MESSAGE)
            self.assertEqual(sess.session_id, "1008611")
            self.assertNotEqual(sess.session_id, "system")

    async def test_4_multi_segment_tts_splits_records_and_falls_back_second_segment(self):
        """场景 4：多段语音按 Record 独立拆分，第二段失败时经 TTS 包装器回退文字且不重发第一段."""
        adapter = _FakeAiocqhttpAdapter()
        rec1 = Record(file="/tmp/seg1.wav")
        rec2 = Record(file="/tmp/seg2.wav")
        # 仅让第二段语音发送抛错
        adapter.fail_predicate = lambda _sess, chain: any(c is rec2 for c in chain)

        ctx = _FakeContext(adapter=adapter)
        ve, _, _ = await create_bound_virtual_event(
            ctx, "napcat-groupbot", "177643627", False, "napcat-groupbot:GroupMessage:177643627"
        )

        # 验证拆分保留原始对象身份
        chunks = split_chain_for_delivery([Plain(text="前导"), rec1, rec2])
        self.assertEqual(len(chunks), 3)
        self.assertIs(chunks[1][0], rec1)
        self.assertIs(chunks[2][0], rec2)

        # 模拟与 tts_emotion_router/core/segment_delivery.py 一致的包装器行为
        def install_pace_records(event, records):
            orig = event.send
            pending = {id(r): txt for r, txt in records}
            delivery_state = {"texts": [], "restore": lambda: setattr(event, "send", orig)}
            event._tts_segment_delivery = delivery_state

            async def wrapped_send(msg):
                matched = [c for c in msg.chain if id(c) in pending]
                try:
                    res = await orig(msg)
                    for c in matched:
                        delivery_state["texts"].append(pending[id(c)])
                    return res
                except Exception:
                    if not matched:
                        raise
                    fallback = [
                        Plain(text=pending[id(c)]) if id(c) in pending else c
                        for c in msg.chain
                    ]
                    return await orig(MessageChain(chain=fallback))
                finally:
                    for c in matched:
                        pending.pop(id(c), None)
                    if not pending:
                        event.send = orig

            event.send = wrapped_send

        async def fake_call_hook(event, hook_type, *args):
            if hook_type == EventType.OnDecoratingResultEvent:
                event.get_result().chain = [Plain(text="前导"), rec1, rec2]
                install_pace_records(event, [(rec1, "第一段语音"), (rec2, "第二段回退文字")])
            return False

        with patch("astrbot.core.pipeline.context_utils.call_event_hook", side_effect=fake_call_hook):
            delivery = await decorate_and_send_proactive_message(
                ve, ctx, "napcat-groupbot:GroupMessage:177643627", [Plain(text="原文")]
            )

        self.assertTrue(delivery.sent)
        self.assertEqual(delivery.sent_chunks_count, 3)
        self.assertEqual(delivery.spoken_texts, ["第一段语音"])
        self.assertEqual(len(adapter.sent_records), 3)
        self.assertIsInstance(adapter.sent_records[0][1][0], Plain)
        self.assertIs(adapter.sent_records[1][1][0], rec1)
        self.assertIsInstance(adapter.sent_records[2][1][0], Plain)
        self.assertEqual(adapter.sent_records[2][1][0].text, "第二段回退文字")
        # 结束后包装器与临时属性必须完全回收
        self.assertFalse(hasattr(ve, "_tts_segment_delivery"))
        self.assertIs(ve.send, ve._proactive_base_send)

    async def test_5_ppnai_excluded_and_cleanup_on_duplicate_cancel(self):
        """场景 5：UMO 插件白名单自动排除 ppnai；去重取消时彻底清理包装器与临时文件."""
        ctx = _FakeContext(
            plugin_set=["astrbot_plugin_group_chat_plus", "astrbot_plugin_ppnai", "meme_manager"]
        )
        plugins = resolve_proactive_plugins_name(ctx, "napcat-groupbot:GroupMessage:177643627")
        self.assertIn("meme_manager", plugins)
        self.assertNotIn("astrbot_plugin_ppnai", plugins)

        adapter = _FakeAiocqhttpAdapter()
        ctx2 = _FakeContext(adapter=adapter)
        ve, _, _ = await create_bound_virtual_event(
            ctx2, "napcat-groupbot", "177643627", False, "napcat-groupbot:GroupMessage:177643627"
        )
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".gif")
        tmp.close()
        restored = False

        def _restore():
            nonlocal restored
            restored = True

        ve._tts_segment_delivery = {"texts": [], "restore": _restore}
        ve.set_extra("meme_manager_temp_files", [tmp.name])
        ve.set_extra("found_emotions", ["happy"])

        cleanup_proactive_event_state(ve)
        self.assertTrue(restored)
        self.assertFalse(os.path.exists(tmp.name))
        self.assertIsNone(ve.get_extra("found_emotions"))
        self.assertIsNone(ve.get_extra("meme_manager_temp_files"))

    async def test_6_decorator_abort_and_fallback_marker_strip_and_prompt_restore(self):
        """场景 6：装饰器清空/停止中止发信；残留标签兜底；无虚拟事件恢复 req.prompt."""
        # 6a. 无虚拟事件时恢复 prompt 与 static_instructions
        req = SimpleNamespace(prompt="", system_prompt="base_sys")
        stopped = await run_proactive_llm_request_hook(
            None,
            req,
            final_message="真实对话上下文",
            static_instructions="主动指令段",
        )
        self.assertFalse(stopped)
        self.assertEqual(req.prompt, "真实对话上下文")
        self.assertIn("主动指令段", req.system_prompt)

        # 6b. 钩子失效残留标签兜底清洗
        leaked = "[EMO:happy]哈哈哈真不错\n&&smile&&"
        self.assertEqual(strip_leaked_control_markers(leaked), "哈哈哈真不错")

        # 6c. 装饰器清空链时中止投递，不触发 after_message_sent
        adapter = _FakeAiocqhttpAdapter()
        ctx = _FakeContext(adapter=adapter)
        ve, _, _ = await create_bound_virtual_event(
            ctx, "napcat-groupbot", "177643627", False, "napcat-groupbot:GroupMessage:177643627"
        )
        after_fired = False

        async def fake_clear_hook(event, hook_type, *args):
            nonlocal after_fired
            if hook_type == EventType.OnDecoratingResultEvent:
                event.get_result().chain = []
            elif hook_type == EventType.OnAfterMessageSentEvent:
                after_fired = True
            return False

        with patch("astrbot.core.pipeline.context_utils.call_event_hook", side_effect=fake_clear_hook):
            delivery = await decorate_and_send_proactive_message(
                ve, ctx, "napcat-groupbot:GroupMessage:177643627", [Plain(text="待清空")]
            )
        self.assertTrue(delivery.aborted_by_hook)
        self.assertFalse(delivery.sent)
        self.assertFalse(after_fired)
        self.assertEqual(len(adapter.sent_records), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
