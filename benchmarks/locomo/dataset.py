import re
from typing import Dict, Any


def conversation_from_locomo(conversation_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    将locomo格式的conversation转换为EviNexus格式
    """
    conversation = conversation_data.get("conversation", {})
    speaker_a = conversation.get("speaker_a", "User")
    speaker_b = conversation.get("speaker_b", "Assistant")

    messages = []

    # 遍历所有session
    session_keys = sorted(
        (k for k in conversation if re.fullmatch(r"session_\d+", k)),
        key=lambda key: int(key.split("_")[1]),
    )

    for session_key in session_keys:
        session = conversation.get(session_key, [])
        if not isinstance(session, list):
            continue

        date_time_key = f"{session_key}_date_time"
        session_time = conversation.get(date_time_key, "")

        if not session_time:
            session_time = "unknown"

        for turn in session:
            speaker = turn.get("speaker", "")
            text = turn.get("text", "")

            if not text:
                continue

            if speaker == speaker_a:
                role = "user"
            elif speaker == speaker_b:
                role = "assistant"
            else:
                role = "user"

            messages.append(
                {
                    "role": role,
                    "content": text,
                    "timestamp": session_time,
                    "metadata": {
                        "speaker": speaker,
                        "dia_id": turn.get("dia_id", ""),
                        "session": session_key,
                        "session_time": session_time,
                    },
                }
            )

    return {"messages": messages, "metadata": {"speaker_a": speaker_a, "speaker_b": speaker_b}}
