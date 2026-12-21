"""Where most of us start: one function, one `mode` string, one growing if/elif ladder.

It works. It is also the code the Strategy pattern exists to replace. Every new way of
chunking means editing this function, every test has to go through it, and the
parameters for one mode (`overlap`) sit in the signature of every other mode.
"""
import re


def chunk_document(text, mode="fixed", size=500, overlap=50, max_chars=500):
    text = text.replace("\r\n", "\n").strip()
    chunks = []
    if mode == "fixed":
        if overlap >= size:
            raise ValueError("overlap must be smaller than size")
        start = 0
        while start < len(text):
            end = min(start + size, len(text))
            chunks.append(text[start:end])
            if end == len(text):
                break
            start = end - overlap
    elif mode == "sentence":
        current = ""
        for sentence in re.findall(r"\S.*?(?:[.!?](?=\s|$)|$)", text, re.S):
            if current and len(current) + 1 + len(sentence) > max_chars:
                chunks.append(current)
                current = sentence
            else:
                current = f"{current} {sentence}" if current else sentence
        if current:
            chunks.append(current)
    elif mode == "markdown":
        # ...and here it gets worse: the markdown mode wants to reuse the sentence mode
        # for long sections, so it calls this very function recursively with another mode.
        sections = re.split(r"\n(?=#{1,6} )", text)
        for section in sections:
            if len(section) <= max_chars:
                chunks.append(section.strip())
            else:
                chunks.extend(chunk_document(section, "sentence", max_chars=max_chars))
    else:
        raise ValueError(f"unknown mode: {mode}")
    return [c.strip() for c in chunks if c.strip()]
