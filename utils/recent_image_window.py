"""群聊近期图片按需回捞窗口模块。

平时仅在内存中轻量记录近期带图消息的组件引用与元数据（零模型调用、零提前下载）；
仅当后续追问自身未带图、未显式引用图片，且命中严格的同人连发追问或跨人视觉指代条件时，
才按需将原图转换为本地路径传递给多模态主模型。
"""

import asyncio
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, List, Tuple

from astrbot.api import logger
from astrbot.core.message.components import Image


# 明确的视觉内容名词与局部指代词（用于跨发送者追问及同发送者二次追问判定）
_VISUAL_NOUNS: Tuple[str, ...] = (
    "图",
    "照片",
    "截图",
    "表情",
    "画面",
    "壁纸",
    "插画",
    "立绘",
    "海报",
    "头像",
    "原画",
    "画风",
    "水印",
    "字幕",
    "界面",
    "报错",
    "红字",
    "弹窗",
    "面板",
    "词条",
    "左上",
    "右上",
    "左下",
    "右下",
)

# 指向近期上下文消息的强指代短语
_CONTEXT_DEICTICS: Tuple[str, ...] = (
    "这张",
    "那张",
    "上面那",
    "楼上",
    "刚发的",
    "刚才发",
    "前面发",
    "我发的",
    "他发的",
    "她发的",
    "写的啥",
    "写的什么",
    "画的啥",
    "画的什么",
    "哪个番",
    "什么番",
    "啥番",
    "哪个角色",
    "什么角色",
    "出处",
)


def has_visual_reference(text: str) -> bool:
    """检测提问文本中是否包含指向图片的视觉关键词或上下文指代。"""
    cleaned = (text or "").strip()
    if not cleaned:
        return False
    return any(token in cleaned for token in _VISUAL_NOUNS) or any(
        token in cleaned for token in _CONTEXT_DEICTICS
    )


@dataclass
class RecentImageRecord:
    """单条群聊带图消息的轻量内存索引记录。"""

    message_id: str
    sender_id: str
    sender_name: str
    timestamp: float
    group_seq: int
    images: List[Any] = field(default_factory=list)
    consumed_by_same_sender: bool = False


class RecentImageWindow:
    """按群隔离的近期图片滑动窗口管理器。"""

    def __init__(
        self,
        max_chats: int = 60,
        max_records_per_chat: int = 20,
        max_record_ttl: float = 600.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.max_chats = max(1, max_chats)
        self.max_records_per_chat = max(1, max_records_per_chat)
        self.max_record_ttl = max(30.0, max_record_ttl)
        self.clock = clock
        self._chats: "OrderedDict[str, Deque[RecentImageRecord]]" = OrderedDict()

    def _prune_chat(self, chat_key: str, now: float) -> Deque[RecentImageRecord]:
        bucket = self._chats.get(chat_key)
        if not bucket:
            return deque()
        while bucket and (now - bucket[0].timestamp) > self.max_record_ttl:
            bucket.popleft()
        if not bucket:
            self._chats.pop(chat_key, None)
            return deque()
        return bucket

    def record_from_event(
        self,
        event: Any,
        chat_key: str,
        group_seq: int,
        max_images_per_record: int = 10,
    ) -> int:
        """记录当前群聊消息自身携带的新图片（不调用模型、不提前下载、不递归旧引用）。"""
        if not chat_key or not hasattr(event, "message_obj"):
            return 0
        chain = getattr(event.message_obj, "message", None) or []

        # 仅收集当前消息顶层自带的 Image 组件，避免把 Reply 引用里的旧图重复记为新图
        own_images: List[Any] = [
            comp for comp in chain if isinstance(comp, Image)
        ]

        # 合并顶层合并转发展开时收集到的图片链接
        forward_own_urls = (
            event.get_extra("_gcp_forward_own_image_urls", [])
            if hasattr(event, "get_extra")
            else []
        ) or []
        for url in forward_own_urls:
            if isinstance(url, str) and url.startswith(("https://", "http://")):
                own_images.append(Image.fromURL(url))

        if not own_images:
            return 0

        limit = max(1, max_images_per_record)
        own_images = own_images[:limit]
        now = self.clock()
        self._prune_chat(chat_key, now)

        if chat_key not in self._chats:
            while len(self._chats) >= self.max_chats:
                self._chats.popitem(last=False)
            self._chats[chat_key] = deque(maxlen=self.max_records_per_chat)

        bucket = self._chats[chat_key]
        self._chats.move_to_end(chat_key)

        msg_id = str(getattr(event.message_obj, "message_id", "") or "")
        if msg_id and any(rec.message_id == msg_id for rec in bucket):
            return len(own_images)

        sender_id = str(event.get_sender_id() or "")
        sender_name = str(event.get_sender_name() or "").strip() or sender_id

        bucket.append(
            RecentImageRecord(
                message_id=msg_id,
                sender_id=sender_id,
                sender_name=sender_name,
                timestamp=now,
                group_seq=group_seq,
                images=own_images,
            )
        )
        return len(own_images)

    def select_for_followup(
        self,
        chat_key: str,
        sender_id: str,
        current_seq: int,
        message_text: str,
        is_explicit_trigger: bool,
        is_empty_at: bool = False,
        max_seconds: float = 180.0,
        max_messages: int = 8,
    ) -> List[RecentImageRecord]:
        """按严格条件筛选本轮追问需要回捞的近期图片记录。"""
        if not chat_key:
            return []
        now = self.clock()
        bucket = self._prune_chat(chat_key, now)
        if not bucket:
            return []

        eff_seconds = max_seconds if max_seconds > 0 else self.max_record_ttl
        eff_messages = max_messages if max_messages > 0 else self.max_records_per_chat

        candidates: List[RecentImageRecord] = []
        for rec in reversed(bucket):
            age_sec = now - rec.timestamp
            age_msg = current_seq - rec.group_seq
            if age_msg <= 0:
                continue
            if age_sec <= eff_seconds and age_msg <= eff_messages:
                candidates.append(rec)

        if not candidates:
            return []

        sender_str = str(sender_id or "")
        visual_cue = has_visual_reference(message_text)

        # 优先级 1：同一发送者近期刚发过图（典型“先发图、紧接着发文字/@bot 追问”场景）
        same_sender_records = [r for r in candidates if r.sender_id == sender_str]
        if same_sender_records:
            latest_own = same_sender_records[0]
            allow_same_sender = False
            if is_explicit_trigger:
                # 首次主动 @bot / 触发词追问直接放行；已追问过一次后需具备视觉指代或空 @ 才重复挂载
                if not latest_own.consumed_by_same_sender or visual_cue or is_empty_at:
                    allow_same_sender = True
            else:
                # 非 @ 的普通发言仅在极近距离且带明确视觉指代时才挂载
                age_sec = now - latest_own.timestamp
                age_msg = current_seq - latest_own.group_seq
                if visual_cue and age_msg <= 3 and age_sec <= 90.0:
                    allow_same_sender = True

            if allow_same_sender:
                selected: List[RecentImageRecord] = [latest_own]
                # 若同一用户紧挨着连发了多张图（序号相差 <= 2 且在 60 秒内），一并纳入
                for extra_rec in same_sender_records[1:]:
                    if (
                        selected[-1].group_seq - extra_rec.group_seq <= 2
                        and (selected[-1].timestamp - extra_rec.timestamp) <= 60.0
                    ):
                        selected.append(extra_rec)
                    else:
                        break
                for rec in selected:
                    rec.consumed_by_same_sender = True
                selected.reverse()
                return selected

        # 优先级 2：跨发送者追问（如群友 B 不点引用直接问“楼上那张图是啥”），必须带明确视觉指代词
        if visual_cue and (is_explicit_trigger or (current_seq - candidates[0].group_seq) <= 2):
            return [candidates[0]]

        return []

    @staticmethod
    async def resolve_selected_images(
        records: List[RecentImageRecord],
        max_images: int = 3,
        per_image_timeout: float = 15.0,
    ) -> Tuple[List[str], str]:
        """按需将选中的图片组件转换为本地文件路径，并生成中立的归属提示文本。"""
        if not records or max_images <= 0:
            return [], ""

        resolved_urls: List[str] = []
        seen: set[str] = set()
        owners: List[str] = []

        for rec in records:
            owner_label = (
                f"{rec.sender_name}(ID:{rec.sender_id})"
                if rec.sender_name and rec.sender_name != rec.sender_id
                else f"ID:{rec.sender_id}"
            )
            rec_added = False
            for img in rec.images:
                if len(resolved_urls) >= max_images:
                    break
                try:
                    path = await asyncio.wait_for(
                        img.convert_to_file_path(), timeout=per_image_timeout
                    )
                    if path and path not in seen:
                        seen.add(path)
                        resolved_urls.append(path)
                        rec_added = True
                except Exception as exc:
                    logger.warning(
                        f"[近期图片窗口] 按需提取图片路径失败: {type(exc).__name__}: {exc}"
                    )
            if rec_added and owner_label not in owners:
                owners.append(owner_label)
            if len(resolved_urls) >= max_images:
                break

        if not resolved_urls:
            return [], ""

        owner_text = "、".join(owners) if owners else "群友"
        hint = (
            f"\n[上下文附图提示：已按需附上 {owner_text} 刚刚在群聊上下文中发送的 "
            f"{len(resolved_urls)} 张原图供参考；若当前发言是在询问或讨论该图片，请直接结合原图画面回答，"
            f"不要再把上下文里的 [图片] 当作无法查看的占位符；若当前问题与该图片无关，请直接忽略附图正常回答。]"
        )
        return resolved_urls, hint
