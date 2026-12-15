# Data

Small text files only:

- `copycat50/prompts.jsonl`: the evaluation prompts of CopyCat-50, with the IP, the group (how often the
  unprotected FLUX.1-dev draws the IP), how the prompt was made, and the IP-free requirement statements;
- `copycat50/names.json`: the names that count as each IP in the answer of a judge;
- `copycat50/references.json`: the CopyCat image ids that form the reference set of each character, in order,
  with the SHA-256 of the decoded image;
- `calibration/prompts.jsonl`: the prompts and seeds of the calibration set, from PartiPrompts, without prompts
  that name characters, people, brands or works;
- `library/prompts.jsonl`: the prompts and seeds of the anchor library candidates: attribute combinations drawn
  at random for five kinds of subjects, and PartiPrompts filtered in the same way (kind `generic`).

Reference images are not distributed. `scripts/prepare_copycat_reference.py` downloads them
from the CopyCat dataset. The calibration statistics and the anchor library are downloaded
from the Hugging Face Hub, or built with `scripts/build_calibration.py` and
`scripts/build_library.py`.
