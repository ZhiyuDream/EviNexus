from pathlib import Path
from string import Template

_TEMPLATE = Template(Path(__file__).with_name("split.txt").read_text(encoding="utf-8"))


def build_batch_split_fragment_prompt(turns):
    """
    Build batch fragment splitting prompt for multiple turns.
    turns: List of dialogue turns, each as dict with speaker and text.
    Returns: prompt string.
    """
    context = "\n".join([f"{turn['speaker']}: {turn['text']}" for turn in turns])
    return _TEMPLATE.substitute(context=context)
