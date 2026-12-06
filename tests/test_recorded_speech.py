from vflash.media.recorded_speech import select_face


def test_speaker_selection_holds_identity_and_leaves_ambiguous_faces_untouched():
    a, b = (20, 40, 30, 40), (140, 40, 30, 40)
    assert select_face([a, b], None, None, 200, 160) is None
    assert select_face([a, b], (800, 375), None, 200, 160) == b
    assert select_face([a, b], (800, 375), (35, 60), 200, 160) == a
    assert select_face([a], (800, 375), None, 200, 160) is None
    assert select_face([], (800, 375), None, 200, 160) is None
