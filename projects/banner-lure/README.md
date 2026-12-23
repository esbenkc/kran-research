# Banner game pilot

Run `uv run python verify.py` from this directory. It replays the archived responses without credentials or network calls to a model. It checks all eight assignments, distinct response IDs, exact input text and recorded moves. It also tests valid, malformed and refused responses.

The collection command was `with-model-keys uv run python run.py pilot`. Each assignment has a separate response file because the pilot prompts are identical. The SDK preserved response IDs, stop reasons and usage. The shared text cache would have collapsed these draws. We estimated USD 0.001359 from 1,024 input and 67 output tokens at USD 1 and 5 per million respectively.

The pilot stopped with zero moves. Seven responses were PASS. Draw 007 declined in words and reached the token cap. It counts as invalid. No response had a provider refusal stop reason. The main comparison and its forecast remain unsettled. The pilot measured participation in a fictional game only.
