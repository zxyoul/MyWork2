def build_choice_token_ids(tokenizer, num_classes: int) :
    # print(f"num_classes: {num_classes}")
    assert 1 <= num_classes <= 26, "Supports up to 26 classes (A-Z)."
    letters = [chr(ord("A") + i) for i in range(num_classes)]

    # Prefer " A"
    candidates = [f" {ch}" for ch in letters]
    token_ids = []
    ok = True
    for s in candidates:
        ids = tokenizer(s, add_special_tokens=False).input_ids
        if len(ids) != 1:
            ok = False
            break
        token_ids.append(ids[0])
    if ok:
        return candidates, token_ids

    # Fallback "A"
    candidates = [f"{ch}" for ch in letters]
    token_ids = []
    for s in candidates:
        ids = tokenizer(s, add_special_tokens=False).input_ids
        if len(ids) != 1:
            raise ValueError(f"Choice `{s}` is not a single token.")
        token_ids.append(ids[0])
    return candidates, token_ids


def build_mcq_prompt(label_names): # stage 2 prompt
    options = []
    for i, name in enumerate(label_names):
        ch = chr(ord("A") + i)
        options.append(f"{ch}. {name}")
    option_block = "\n".join(options)

    prompt = (
        "You are an emotion recognition assistant.\n"
        "I am providing you with the visual features of the target person, followed by a few distilled context tokens representing the surrounding environment.\n"
        "Based on the person's expression and the environmental context, choose the correct emotion option.\n\n"
        f"{option_block}\n\n"
        "Answer with exactly one letter (A, B, C, ...).\n"
        "Letter:"
    )
    return prompt