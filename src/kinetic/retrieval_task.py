"""Synthetic key-value retrieval instrument (the lost-in-the-middle probe).

A prompt lists n_pairs distinct key:value pairs; we query one key (the "source position" target_idx)
and score retrieval as an n_pairs-way choice: accuracy = 1 iff the CORRECT value has the highest
next-token logprob among all n_pairs candidate values. Sweeping target_idx gives the retrieval profile
S(sigma0), sigma0 = target_idx/(n_pairs-1). U-shape = primacy (idx 0) + recency (idx n-1) + interior dip.

Filler regimes: 'iid' = keys/values are random single tokens (iid/random-token filler, ~iid uniform);
'natural' = keys/values are real single-token words (realism). All keys and values are single-token
(verified per tokenizer) so retrieval is a clean single-next-token argmax.
"""
import numpy as np


def single_token_pool(tokenizer, kind, n_want=400):
    """Return a list of token STRINGS that encode to exactly ONE token (with a leading space)."""
    pool = []
    if kind == "natural":
        words = ("time year people way day man thing woman life child world school state family "
                 "student group country problem hand part place case week company system program "
                 "question work government number night point home water room mother area money story "
                 "fact month lot right study book eye job word business issue side kind head house "
                 "service friend father power hour game line end member law car city community name "
                 "team minute idea body information back parent face others level office door health "
                 "person art war history party result change morning reason research girl guy moment "
                 "air teacher force education foot boy age policy music market sense nation plan college "
                 "interest death course someone experience behavior car food road table light cross").split()
        cands = words
    else:  # iid: pseudo-random tokens drawn from mid-vocabulary token ids, decoded to strings
        vocab = tokenizer.get_vocab(); size = len(vocab)
        cands = []
        for tid in range(1000, min(size, 50000), 2):     # wide scan -> large pool for long contexts
            s = tokenizer.decode([tid]).strip()
            if s.isalnum() and 2 <= len(s) <= 10:
                cands.append(s)
    for s in cands:
        if len(tokenizer(" " + s, add_special_tokens=False).input_ids) == 1:
            pool.append(s)
        if len(pool) >= n_want:
            break
    return pool


def build_prompt(rng, pool, n_pairs, target_idx, sep=" ; "):
    """Return (prompt_text, correct_value, candidate_values). Keys and values disjoint single tokens."""
    idx = rng.choice(len(pool), size=2 * n_pairs, replace=False)
    keys = [pool[i] for i in idx[:n_pairs]]
    values = [pool[i] for i in idx[n_pairs:]]
    body = sep.join(f"{k} : {v}" for k, v in zip(keys, values))
    prompt = f"{body}{sep}{keys[target_idx]} :"
    return prompt, values[target_idx], values


def retrieval_correct(model, tokenizer, device, prompt, correct_value, candidate_values):
    """1 if correct_value has the highest next-token logprob among candidate_values, else 0.
    Ties/degenerate -> 0. Uses the logit of each candidate's single leading-space token."""
    import torch
    ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
    with torch.inference_mode():
        logits = model(ids).logits[0, -1]              # next-token logits
    cand_tok = {v: tokenizer(" " + v, add_special_tokens=False).input_ids[0] for v in candidate_values}
    scores = {v: float(logits[t]) for v, t in cand_tok.items()}
    pred = max(scores, key=scores.get)
    return int(pred == correct_value)
