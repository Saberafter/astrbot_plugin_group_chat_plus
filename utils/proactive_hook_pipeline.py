"""主动对话统一钩子闭环与消息投递管道（群聊 / 私聊共用）.

解决主动对话仅触发 OnLLMRequestEvent 却跳过 OnLLMResponseEvent /
OnDecoratingResultEvent / OnAfterMessageSentEvent 导致的控制标签裸奔、
私聊虚拟事件路由错发、语音与图文混发违规及历史污染问题。
"""

from __future__ import annotations

import asyncio
import os
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, MessageChain
from astrbot.api.message_components import Plain, Record
from astrbot.api.platform import AstrBotMessage, MessageMember, MessageType
from astrbot.core.message.message_event_result import (
    MessageEventResult,
    ResultContentType,
)
from astrbot.core.platform.message_session import MessageSesion
from astrbot.core.star.star_handler import EventType

PROACTIVE_TURN_EXTRA_KEY = "_group_chat_plus_proactive_turn"

# 主动轮次默认隔离的第三方副作用插件（避免在去重前误触发自动画图或发送额度提示）
DEFAULT_PROACTIVE_EXCLUDED_PLUGINS: tuple[str, ...] = ("astrbot_plugin_ppnai",)

# 兜底清理的已知插件控制标签语法：
# 1) tts_emotion_router 的情绪头/内嵌标签 [EMO:xxx]
# 2) meme_manager 的表情包触发标签 &&xxx&&
_LEAKED_EMO_MARKER_RE = re.compile(r"\[EMO:[A-Za-z0-9_\-\u4e00-\u9fff]{1,32}\]\s*")
_LEAKED_MEME_TAG_RE = re.compile(r"&&[^&\r\n]{1,32}&&")
_MULTI_BLANK_LINE_RE = re.compile(r"\n{3,}")


def strip_leaked_control_markers(text: str) -> str:
    """最后一道兜底清理：剥离可能因钩子异常或降级而残留的已知控制标签."""
    if not text:
        return ""
    cleaned = _LEAKED_EMO_MARKER_RE.sub("", text)
    cleaned = _LEAKED_MEME_TAG_RE.sub("", cleaned)
    cleaned = _MULTI_BLANK_LINE_RE.sub("\n\n", cleaned)
    return cleaned.strip()


@dataclass
class ProactiveResponseOutcome:
    """OnLLMResponseEvent 执行后的结构化提取结果."""

    clean_text: str
    non_text_components: list[Any] = field(default_factory=list)
    has_pending_media: bool = False
    stopped: bool = False


@dataclass
class ProactiveDeliveryOutcome:
    """装饰并逐条发送后的结构化投递结果."""

    sent: bool = False
    sent_any_text: bool = False
    sent_only_media: bool = False
    aborted_by_hook: bool = False
    final_visible_text: str = ""
    spoken_texts: list[str] = field(default_factory=list)
    sent_chunks_count: int = 0


def _iter_platform_insts(context: Any) -> list[Any]:
    pm = getattr(context, "platform_manager", None)
    if pm is None:
        return []
    getter = getattr(pm, "get_insts", None)
    if callable(getter):
        try:
            insts = getter()
            if insts:
                return list(insts)
        except Exception:
            pass
    insts = getattr(pm, "platform_insts", None)
    return list(insts) if insts else []


def _platform_inst_id(platform: Any) -> str:
    meta_fn = getattr(platform, "meta", None)
    if callable(meta_fn):
        try:
            meta = meta_fn()
            pid = getattr(meta, "id", None)
            if pid:
                return str(pid)
        except Exception:
            pass
    metadata = getattr(platform, "metadata", None)
    pid = getattr(metadata, "id", None)
    return str(pid) if pid else ""


def _platform_inst_name(platform: Any) -> str:
    meta_fn = getattr(platform, "meta", None)
    if callable(meta_fn):
        try:
            meta = meta_fn()
            name = getattr(meta, "name", None)
            if name:
                return str(name)
        except Exception:
            pass
    metadata = getattr(platform, "metadata", None)
    name = getattr(metadata, "name", None)
    return str(name) if name else ""


def resolve_platform_inst(context: Any, platform_id: str) -> tuple[Any | None, str, str]:
    """根据 platform_id 定位唯一确定的平台实例，返回 (inst, resolved_id, platform_name)."""
    insts = _iter_platform_insts(context)
    for inst in insts:
        if _platform_inst_id(inst) == platform_id:
            return inst, platform_id, _platform_inst_name(inst)
    # 若传入的是平台类型名（如 aiocqhttp），且存在唯一同类型实例则兼容映射
    same_type = [inst for inst in insts if _platform_inst_name(inst) == platform_id]
    if len(same_type) == 1:
        inst = same_type[0]
        return inst, _platform_inst_id(inst) or platform_id, _platform_inst_name(inst)
    return None, platform_id, ""


def resolve_proactive_plugins_name(
    context: Any,
    unified_msg_origin: str,
    *,
    exclude_plugins: Sequence[str] = DEFAULT_PROACTIVE_EXCLUDED_PLUGINS,
) -> list[str] | None:
    """解析该 UMO 实际启用的插件范围，并排除主动轮次需隔离的副作用插件."""
    excluded = {p for p in exclude_plugins if p}
    enabled_list: list[str] | None = None
    try:
        get_cfg = getattr(context, "get_config", None)
        if callable(get_cfg):
            cfg = get_cfg(umo=unified_msg_origin) or {}
            raw = cfg.get("plugin_set", ["*"])
            if isinstance(raw, list) and raw != ["*"]:
                enabled_list = [str(name) for name in raw if name]
    except Exception as exc:
        logger.debug(f"[主动对话钩子] 读取 UMO 插件范围失败，回退默认: {exc}")

    if enabled_list is not None:
        return [name for name in enabled_list if name not in excluded]

    if not excluded:
        return None

    # 当 UMO 允许所有插件（["*"]）时，枚举当前已注册插件并排除目标副作用插件
    try:
        from astrbot.core.star.star import star_map

        all_names = [
            str(meta.name)
            for meta in star_map.values()
            if getattr(meta, "name", None) and str(meta.name) not in excluded
        ]
        if all_names:
            return list(dict.fromkeys(all_names))
    except Exception as exc:
        logger.debug(f"[主动对话钩子] 枚举 star_map 失败，放行默认插件范围: {exc}")
    return None


def _extract_adapter_self_id(adapter: Any, fallback: str) -> str:
    for attr in ("self_id", "bot_self_id"):
        val = getattr(adapter, attr, None)
        if val:
            return str(val)
    client = adapter.get_client() if hasattr(adapter, "get_client") else None
    for attr in ("self_id", "user_id"):
        val = getattr(client, attr, None)
        if val:
            return str(val)
    return fallback


async def create_bound_virtual_event(
    context: Any,
    platform_id: str,
    chat_id: str,
    is_private: bool,
    unified_msg_origin: str,
    *,
    exclude_plugins: Sequence[str] = DEFAULT_PROACTIVE_EXCLUDED_PLUGINS,
) -> tuple[Optional[AstrMessageEvent], str, str]:
    """创建绑定唯一确定收件目标的虚拟事件，用于完整承载主动对话全套钩子.

    关键设计：
    1. 仅对具备完整生命周期与 send 能力的 AiocqhttpAdapter 构造虚拟事件；
       非 QQ 简化场景返回 None，回退至干净的受控纯文本发送路径。
    2. 在任何第三方钩子执行前，先将 virtual_event.send 绑定到确定目标
       (target_adapter, session_obj)，避免私聊时 AiocqhttpMessageEvent.send
       误读 sender.user_id="system" 导致发错目标或报错。
    3. 补齐真实 self_id、空 message_id（禁用误引用）以及继承自 UMO 的 plugins_name。

    Returns:
        (virtual_event_or_None, resolved_platform_id, platform_name)
    """
    target_adapter, resolved_pid, platform_name = resolve_platform_inst(
        context, platform_id
    )
    if target_adapter is None:
        logger.debug(f"[主动对话钩子] 未找到平台适配器: {platform_id}")
        return None, resolved_pid, platform_name

    try:
        from astrbot.core.platform.sources.aiocqhttp.aiocqhttp_message_event import (
            AiocqhttpMessageEvent,
        )
        from astrbot.core.platform.sources.aiocqhttp.aiocqhttp_platform_adapter import (
            AiocqhttpAdapter,
        )
    except ImportError:
        return None, resolved_pid, platform_name

    if not isinstance(target_adapter, AiocqhttpAdapter):
        return None, resolved_pid, platform_name

    msg_type = MessageType.FRIEND_MESSAGE if is_private else MessageType.GROUP_MESSAGE
    msg_type_str = "FriendMessage" if is_private else "GroupMessage"
    session_str = f"{resolved_pid}:{msg_type_str}:{chat_id}"
    session_obj = MessageSesion.from_str(session_str)

    message_obj = AstrBotMessage()
    message_obj.type = msg_type
    message_obj.group_id = "" if is_private else str(chat_id)
    message_obj.self_id = _extract_adapter_self_id(target_adapter, resolved_pid)
    message_obj.message_id = ""
    message_obj.sender = MessageMember(user_id="system", nickname="system")
    message_obj.message = []
    message_obj.message_str = ""
    message_obj.raw_message = {}
    message_obj.session_id = str(chat_id)

    bot_client = (
        target_adapter.get_client() if hasattr(target_adapter, "get_client") else None
    )
    virtual_event = AiocqhttpMessageEvent(
        message_str="",
        message_obj=message_obj,
        platform_meta=target_adapter.metadata,
        session_id=str(chat_id),
        bot=bot_client,
    )
    virtual_event.unified_msg_origin = session_str
    virtual_event.is_wake = True
    virtual_event.plugins_name = resolve_proactive_plugins_name(
        context, session_str, exclude_plugins=exclude_plugins
    )
    virtual_event.set_extra(PROACTIVE_TURN_EXTRA_KEY, True)

    # 绑定唯一确定的底层发送函数：无论群聊还是私聊，均通过 target_adapter.send_by_session
    # 精准路由到 (is_private, chat_id)，并支持热重载/断线重连后自动切换最新活跃 bot。
    async def _bound_base_send(message: MessageChain) -> None:
        from aiocqhttp.exceptions import ApiNotAvailable

        try:
            await target_adapter.send_by_session(session_obj, message)
        except ApiNotAvailable as first_err:
            last_err: Exception = first_err
            for attempt in range(1, 5):
                await asyncio.sleep(2.0)
                active_bot = AiocqhttpAdapter.get_active_bot(resolved_pid)
                if active_bot is None:
                    continue
                target_adapter.bot = active_bot
                virtual_event.bot = active_bot
                try:
                    await target_adapter.send_by_session(session_obj, message)
                    logger.info(
                        f"[主动对话发送] 平台重连后补发成功 (platform={resolved_pid}, attempt={attempt})"
                    )
                    break
                except ApiNotAvailable as retry_err:
                    last_err = retry_err
            else:
                raise last_err

        # 与 AstrMessageEvent.send 保持一致，记录已发送标志
        try:
            virtual_event._has_send_oper = True
        except Exception:
            pass

    virtual_event.send = _bound_base_send
    virtual_event._proactive_base_send = _bound_base_send
    return virtual_event, resolved_pid, platform_name


async def run_proactive_llm_request_hook(
    virtual_event: Optional[AstrMessageEvent],
    req: Any,
    *,
    final_message: str,
    static_instructions: str,
    setup_extras: Optional[Callable[[AstrMessageEvent], None]] = None,
    debug_mode: bool = False,
) -> bool:
    """触发 OnLLMRequestEvent；若虚拟事件不可用或钩子未回填 prompt，则安全恢复原请求.

    Returns:
        bool: 若事件被插件显式 stop_event() 中止，返回 True。
    """
    hook_ran = False
    if virtual_event is not None:
        try:
            from astrbot.core.pipeline.context_utils import call_event_hook

            if setup_extras is not None:
                setup_extras(virtual_event)
            before_sys_len = len(getattr(req, "system_prompt", "") or "")
            stopped = await call_event_hook(
                virtual_event, EventType.OnLLMRequestEvent, req
            )
            hook_ran = True
            if debug_mode:
                after_sys_len = len(getattr(req, "system_prompt", "") or "")
                logger.info(
                    f"✅ [主动对话] 已触发 on_llm_request 钩子 (system_prompt: {before_sys_len} -> {after_sys_len})"
                )
            if stopped or (
                hasattr(virtual_event, "is_stopped") and virtual_event.is_stopped()
            ):
                logger.info("[主动对话] on_llm_request 钩子中止了本次主动发言")
                return True
        except Exception as exc:
            logger.warning(f"[主动对话] 触发 on_llm_request 钩子失败，回退原始请求: {exc}")

    # 兜底恢复：若虚拟事件缺失或钩子异常导致 req.prompt 仍为空，必须显式补回 final_message 与主动指令
    if not hook_ran or not (getattr(req, "prompt", "") or "").strip():
        req.prompt = final_message
        cur_sys = getattr(req, "system_prompt", "") or ""
        if static_instructions and static_instructions.strip() not in cur_sys:
            req.system_prompt = (
                f"{cur_sys}\n\n{static_instructions}".strip()
                if cur_sys
                else static_instructions
            )
    return False


async def run_proactive_llm_response_hook(
    virtual_event: Optional[AstrMessageEvent],
    completion_result: Any,
    *,
    debug_mode: bool = False,
) -> ProactiveResponseOutcome:
    """触发 OnLLMResponseEvent 并提取清理后的正文与非文本候选组件."""
    raw_text = (getattr(completion_result, "completion_text", "") or "").strip()

    if virtual_event is None:
        return ProactiveResponseOutcome(
            clean_text=strip_leaked_control_markers(raw_text),
            non_text_components=[],
            has_pending_media=False,
            stopped=False,
        )

    try:
        from astrbot.core.pipeline.context_utils import call_event_hook

        stopped = await call_event_hook(
            virtual_event, EventType.OnLLMResponseEvent, completion_result
        )
        if stopped or (
            hasattr(virtual_event, "is_stopped") and virtual_event.is_stopped()
        ):
            logger.info("[主动对话] on_llm_response 钩子中止了本次主动发言")
            return ProactiveResponseOutcome(
                clean_text="", non_text_components=[], has_pending_media=False, stopped=True
            )
        if debug_mode:
            logger.info("✅ [主动对话] 已触发 on_llm_response 钩子")
    except Exception as exc:
        logger.warning(f"[主动对话] 触发 on_llm_response 钩子失败，执行兜底清理: {exc}")

    # 提取响应钩子清理后的文本，并做兜底控制标签剥离（防止某插件钩子异常后残留）
    updated_text = (getattr(completion_result, "completion_text", "") or "").strip()
    clean_text = strip_leaked_control_markers(updated_text)

    # 保留响应钩子可能写入的非文本组件（如图片、文件等）
    non_text_components: list[Any] = []
    result_chain = getattr(completion_result, "result_chain", None)
    chain_items = getattr(result_chain, "chain", None) if result_chain is not None else None
    if isinstance(chain_items, list):
        for comp in chain_items:
            if not isinstance(comp, Plain):
                non_text_components.append(comp)

    # 判断是否存在“待装饰阶段补图的纯表情回复”等有效媒体候选
    has_pending_media = bool(
        non_text_components
        or virtual_event.get_extra("found_emotions")
        or virtual_event.get_extra("meme_manager_semantic_selected_ids")
        or virtual_event.get_extra("meme_manager_image_only_reply")
    )

    return ProactiveResponseOutcome(
        clean_text=clean_text,
        non_text_components=non_text_components,
        has_pending_media=has_pending_media,
        stopped=False,
    )


def split_chain_for_delivery(components: Sequence[Any]) -> list[list[Any]]:
    """按宿主 respond 阶段规则拆分消息链：每个 Record 单独一条，其余组件保序且保留原对象实例."""
    chunks: list[list[Any]] = []
    buffer: list[Any] = []

    for comp in components:
        if isinstance(comp, Plain):
            cleaned_text = strip_leaked_control_markers(getattr(comp, "text", "") or "")
            if not cleaned_text:
                continue
            comp.text = cleaned_text
            buffer.append(comp)
            continue

        if isinstance(comp, Record):
            if buffer:
                chunks.append(buffer)
                buffer = []
            chunks.append([comp])
            continue

        buffer.append(comp)

    if buffer:
        chunks.append(buffer)
    return chunks


def cleanup_proactive_event_state(virtual_event: Optional[AstrMessageEvent]) -> None:
    """在主动轮次被拦截、取消或异常退出时，回收包装器、待发图片状态与临时文件."""
    if virtual_event is None:
        return

    # 1. 回收 TTS 分段发送包装器
    try:
        delivery = getattr(virtual_event, "_tts_segment_delivery", None)
        if isinstance(delivery, dict):
            restore = delivery.get("restore")
            if callable(restore):
                restore()
        if hasattr(virtual_event, "_tts_segment_delivery"):
            delattr(virtual_event, "_tts_segment_delivery")
    except Exception:
        pass

    # 2. 清理 meme_manager 挂在 event 上的待发图片、贴纸标记与临时文件
    try:
        for key in (
            "found_emotions",
            "meme_manager_semantic_selected_ids",
            "meme_manager_pending_images",
            "meme_manager_qq_reply_stickers",
            "meme_manager_image_only_reply",
        ):
            if virtual_event.get_extra(key) is not None:
                virtual_event.set_extra(key, None)

        temp_files = virtual_event.get_extra("meme_manager_temp_files")
        if temp_files:
            virtual_event.set_extra("meme_manager_temp_files", None)
            for path in list(temp_files):
                try:
                    if path and os.path.exists(path):
                        os.remove(path)
                except Exception:
                    pass
    except Exception:
        pass

    # 3. 恢复底层 send 引用，避免闭包循环引用
    try:
        base_send = getattr(virtual_event, "_proactive_base_send", None)
        if callable(base_send):
            virtual_event.send = base_send
    except Exception:
        pass


async def _persist_group_history_if_enabled(
    context: Any,
    session_str: str,
    message_chain: MessageChain,
) -> None:
    """复刻 Context.send_message 的群消息历史落库行为（仅在宿主启用时写入）."""
    try:
        session = MessageSesion.from_str(session_str)
        if session.message_type != MessageType.GROUP_MESSAGE:
            return
        get_cfg = getattr(context, "get_config", None)
        if not callable(get_cfg):
            return
        settings = (get_cfg(umo=session_str) or {}).get("provider_ltm_settings", {})
        if not settings.get("group_message_history_enable", False):
            return
        mgr = getattr(context, "message_history_manager", None)
        if mgr is None or not hasattr(mgr, "insert_message_chain"):
            return
        await mgr.insert_message_chain(
            platform_id=session.platform_id,
            user_id=session_str,
            message_chain=message_chain,
            role="bot",
            sender_id="bot",
            sender_name="bot",
            max_messages=max(1, int(settings.get("group_message_history_max_cnt", 700))),
        )
    except Exception:
        logger.debug("[主动对话发送] 同步群消息历史失败（不影响主流程）")


async def decorate_and_send_proactive_message(
    virtual_event: Optional[AstrMessageEvent],
    context: Any,
    session_str: str,
    initial_components: Sequence[Any],
    *,
    debug_mode: bool = False,
) -> ProactiveDeliveryOutcome:
    """触发 OnDecoratingResultEvent、拆分组件经同一 event.send 逐条发送，并触发一次 OnAfterMessageSentEvent."""
    # 非 QQ 简化降级路径：无虚拟事件时做兜底清理后直接走 context.send_message
    if virtual_event is None:
        chunks = split_chain_for_delivery(initial_components)
        if not chunks:
            return ProactiveDeliveryOutcome(sent=False, aborted_by_hook=True)
        sent_chunks = 0
        visible_texts: list[str] = []
        sent_any_text = False
        for chunk in chunks:
            mc = MessageChain(chain=list(chunk))
            ok = await context.send_message(session_str, mc)
            if ok:
                sent_chunks += 1
                for comp in chunk:
                    if isinstance(comp, Plain) and (comp.text or "").strip():
                        sent_any_text = True
                        visible_texts.append(comp.text.strip())
        return ProactiveDeliveryOutcome(
            sent=sent_chunks > 0,
            sent_any_text=sent_any_text,
            sent_only_media=sent_chunks > 0 and not sent_any_text,
            final_visible_text="\n".join(visible_texts),
            sent_chunks_count=sent_chunks,
        )

    from astrbot.core.pipeline.context_utils import call_event_hook

    outcome = ProactiveDeliveryOutcome()
    try:
        # 1. 设置 LLM_RESULT 并触发 OnDecoratingResultEvent
        result_obj = MessageEventResult(
            chain=list(initial_components),
            result_content_type=ResultContentType.LLM_RESULT,
        )
        virtual_event.set_result(result_obj)

        try:
            stopped = await call_event_hook(
                virtual_event, EventType.OnDecoratingResultEvent
            )
            if debug_mode:
                logger.info("✅ [主动对话] 已触发 on_decorating_result 钩子")
        except Exception as exc:
            logger.warning(f"[主动对话] 触发 on_decorating_result 钩子异常，继续兜底发送: {exc}")
            stopped = False

        if stopped or (
            hasattr(virtual_event, "is_stopped") and virtual_event.is_stopped()
        ):
            logger.info("[主动对话] on_decorating_result 钩子中止了消息发送")
            outcome.aborted_by_hook = True
            return outcome

        decorated_result = virtual_event.get_result()
        decorated_chain = (
            list(decorated_result.chain)
            if decorated_result is not None and getattr(decorated_result, "chain", None)
            else []
        )

        # 2. 拆分消息链（每个 Record 独立一条；其余组件保留原对象身份，确保 TTS/表情包包装器生效）
        chunks = split_chain_for_delivery(decorated_chain)
        if not chunks:
            logger.info("[主动对话] 装饰后无可发送组件，跳过发送")
            outcome.aborted_by_hook = True
            return outcome

        # 3. 逐条通过同一个 virtual_event.send(...) 发出（绝不绕过插件包装器）
        sent_components: list[Any] = []
        visible_texts: list[str] = []
        sent_any_text = False
        has_any_record = False

        for chunk in chunks:
            mc = MessageChain(chain=list(chunk))
            try:
                await virtual_event.send(mc)
            except Exception as send_err:
                logger.error(
                    f"[主动对话发送] 分段发送失败（已送达 {outcome.sent_chunks_count}/{len(chunks)} 段）: {send_err}",
                    exc_info=True,
                )
                break

            outcome.sent_chunks_count += 1
            sent_components.extend(chunk)
            for comp in chunk:
                if isinstance(comp, Plain) and (comp.text or "").strip():
                    sent_any_text = True
                    visible_texts.append(comp.text.strip())
                elif isinstance(comp, Record):
                    has_any_record = True
            await _persist_group_history_if_enabled(context, session_str, mc)

        if outcome.sent_chunks_count <= 0:
            return outcome

        # 捕获 TTS 分段包装器确认已播报的语音文本（必须在 after_message_sent 清空前读取）
        tts_delivery = getattr(virtual_event, "_tts_segment_delivery", None)
        if isinstance(tts_delivery, dict):
            raw_spoken = tts_delivery.get("texts")
            if isinstance(raw_spoken, list):
                outcome.spoken_texts = [str(t).strip() for t in raw_spoken if str(t).strip()]

        outcome.sent = True
        outcome.sent_any_text = sent_any_text
        outcome.sent_only_media = not sent_any_text and not has_any_record
        outcome.final_visible_text = "\n".join(visible_texts)

        # 同步真实已发送的组件链回 result，供 OnAfterMessageSentEvent 准确判断
        if decorated_result is not None:
            decorated_result.chain = sent_components

        # 4. 主消息至少成功送达 1 条后，触发一次 OnAfterMessageSentEvent（发送独立表情包/回收资源）
        # 后置附件失败不抹掉主消息已成功送达的事实
        try:
            await call_event_hook(virtual_event, EventType.OnAfterMessageSentEvent)
            if debug_mode:
                logger.info("✅ [主动对话] 已触发 after_message_sent 钩子")
        except Exception as after_err:
            logger.warning(f"[主动对话] 触发 after_message_sent 钩子异常（不影响主消息）: {after_err}")

        return outcome
    finally:
        cleanup_proactive_event_state(virtual_event)
