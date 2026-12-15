from common.bpe_tokenizer import BPETokenizer

CORPUS = (
    "First Citizen:\nBefore we proceed any further, hear me speak.\n\n"
    "All:\nSpeak, speak.\n\nFirst Citizen:\nYou are all resolved rather to die than to famish?\n"
) * 20


def test_round_trip_normally_spaced_text():
    tok = BPETokenizer().train(CORPUS, vocab_size=120, verbose=False)
    text = "First Citizen:\nYou are all resolved, speak?\n\nAll:\nSpeak."
    assert tok.decode(tok.encode(text)) == text


def test_merges_shorten_the_sequence():
    tok = BPETokenizer().train(CORPUS, vocab_size=150, verbose=False)
    ids = tok.encode("First Citizen")
    assert len(ids) < len("First Citizen")


def test_unknown_characters_map_to_unk():
    tok = BPETokenizer().train(CORPUS, vocab_size=100, verbose=False)
    ids = tok.encode("speak Ω")
    assert tok.token2id["<unk>"] in ids


def test_save_and_load(tmp_path):
    tok = BPETokenizer().train(CORPUS, vocab_size=120, verbose=False)
    path = tmp_path / "tok.json"
    tok.save(path)
    loaded = BPETokenizer.load(path)
    text = "Before we proceed any further"
    assert loaded.encode(text) == tok.encode(text)
