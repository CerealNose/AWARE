# Language interface

The language model is a translator, not the mind.

1. Your message is sorted into one of nine topics, by a language model or by keywords.
2. The Mind supplies facts on that topic, each marked *observed*, *predicted*, *measured* or *built in*.
3. A language model may reword them. With none connected, the facts are shown as they are.
4. Wording is thrown away if it contains a number that is not in the facts, claims a feeling, or is far too long.
5. The facts stay visible under every reworded reply.

If AWARE has nothing on the topic, it says so. You can choose to see the language model's own answer as well. It is marked as not AWARE's, and is not stored as knowledge.

## Providers

None, Ollama, any OpenAI-compatible server (including llama.cpp and LM Studio) and Anthropic. API keys are read from an environment variable when used, and never saved, shown or logged. A model that would send messages off the computer, including Ollama's "cloud" models, is refused until you allow it.

## Known weakness

The check catches invented numbers and claims of feeling. It cannot catch every distortion, such as a reversed meaning. That is why the facts are always shown.

## Measured on 29 December 2026

36 messages with known topics, once per model, on a Windows 11 PC with an RTX 3060. Training had finished. Other desktop programs were open.

| | Topic recognised | Wording rejected | Failed calls | Median reply |
|---|---|---|---|---|
| Keywords, no model | 58% | none | none | under 0.1 s |
| llava:7b | 36% | 2 of 36 | 0 | 20 s |
| qwen3-vl:2b-thinking | 58%, all from the keyword fallback | 20 of 36 (empty) | 16 of 36 | 33 s |

An earlier run, made while training used the card, gave the same scores and slower replies. Neither installed model recognises topics better than keywords. The interface works, but its understanding is weak. The messages were written by the project, and the keywords by the same author.

The screenshot of the conversation shows a small distortion that the check let through. AWARE's fact was "I expect berry A to feed me more often". llava:7b turned it into "I recommend eating berry A".

**Independence.** Over 5,000 steps the core in the laboratory (standard, seed 1) took identical actions with the interface off, with keywords, with a broken model, with a lying model and with qwen3-vl.
