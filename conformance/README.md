# Coordinate conformance vectors

`coordinates.json` is the specification for what a computer-use coordinate
means, as test vectors rather than as prose.

It exists because this repository is not the only implementation. The Playwright
runner in
[agentscore](https://github.com/iamwaleediqbal/agentscore) drives a browser in
TypeScript and has to read the same numbers the same way; a comment in one
repository saying it "mirrors polyact" is a claim nobody can check, and the
failure mode when it drifts is silent — every click lands in the top-left
quarter of the screen and the model looks like it cannot see.

So both implementations read this file and assert against it. If either one's
arithmetic moves, its own test suite goes red against a spec the other one is
still following.

## What is in it

`spaces` — the six coordinate spaces, the conversion rule for each, and which
providers emit them.

`smart_resize` — the rule that turns a screenshot into the image a Qwen2.5-VL
based model sees, and `cases` for it: a screen and a pixel budget in, the
resized size out. The cases cover sides that are not a multiple of the factor,
a screen above `max_pixels`, a screen below `min_pixels`, and sides that are an
exact half of the factor away from two multiples.

The half cases are the ones a port gets wrong. The reference is Python, whose
`round` sends an exact half to the even neighbour: 2.5 becomes 2 and 3.5
becomes 4. JavaScript's `Math.round` sends both up. A 70x42 screen resizes to
56x56 here and to 84x56 under round-half-up.

`declarations` — what each model's provider documents, and the models with
nothing published, which are resolved from their own coordinates instead of
guessed at.

`conversions` — the vectors. Each carries:

| field | meaning |
|---|---|
| `space` | which space the raw values are in |
| `raw` | what the model emitted |
| `screen` | the screenshot that was sent to it |
| `resize` | for `resized_pixel`: the factor and pixel budget of the checkpoint |
| `resized` | for `resized_pixel`: the image the model saw, from `smart_resize` |
| `exact` | the conversion before rounding — what a consumer working in floating-point CSS pixels must match |
| `pixels` | polyact's own contract: `exact`, rounded with a half going to the even pixel, then clamped into the screen |
| `why` | what this case is for |

The split between `exact` and `pixels` is deliberate. The conversion is shared;
the rounding contract is not necessarily. A consumer that keeps sub-pixel
positions is still conformant as long as it agrees before rounding, and says so.

## Regenerating

```bash
python conformance/generate.py
```

It imports `polyact` and writes the file, so the vectors can never disagree with
the library that produced them. `exact` and the resized sizes are spelled out a
second time in the generator, and it stops if the two disagree. Committed rather than generated at test time,
because a spec that rebuilds itself from the implementation it is meant to
constrain is not a spec.
