"""Normaliser offset map, checksum validators and value extraction."""
from __future__ import annotations

from hypothesis import given
from hypothesis import strategies as st

from voiceguard.extract import extract_values, parse_expected_date
from voiceguard.normalize import normalize
from voiceguard.validators import (is_aadhaar, is_card, is_pan, luhn_check_digit, luhn_valid, mask_digits,
                                   verhoeff_check_digit, verhoeff_valid)


# ---------------------------------------------------------------- normaliser
def test_spoken_digits_become_digits_with_offsets():
    raw = "my card is four one one one ok"
    n = normalize(raw)
    assert "4111" in n.text
    i = n.text.index("4111")
    a, b = n.to_original(i, i + 4)
    assert raw[a:b] == "four one one one"


def test_devanagari_digits_zero_width_and_homoglyphs():
    assert "4111" in normalize("४१११").text
    assert "4111" in normalize("4​1​1​1").text
    assert "otp" in normalize("ОТР").text                 # Cyrillic О, Т, Р
    assert "otp" in normalize("ＯＴＰ").text               # full-width


def test_compositional_and_hindi_numbers():
    assert "5120" in normalize("five thousand one hundred twenty").text
    assert "45" in normalize("char paanch").text


def test_ambiguous_words_are_not_numbers_in_plain_prose():
    # "do" (Hindi two), "oh", "tin" are ordinary words unless in a numeric run.
    t = normalize("Please do it, oh well, the tin can").text
    assert not any(c.isdigit() for c in t)


@given(st.text(max_size=80))
def test_offset_map_is_total_and_monotone(raw):
    n = normalize(raw)
    assert len(n.starts) == len(n.ends) == len(n.text)
    for i in range(len(n.text)):
        assert 0 <= n.starts[i] < n.ends[i] <= len(raw)
        if i:
            assert n.starts[i] >= n.starts[i - 1]
    if n.text:
        a, b = n.to_original(0, len(n.text))
        assert 0 <= a < b <= len(raw)


# ---------------------------------------------------------------- validators
@given(st.text(alphabet="0123456789", min_size=12, max_size=18))
def test_luhn_check_digit_roundtrip(partial):
    assert luhn_valid(partial + luhn_check_digit(partial))


@given(st.text(alphabet="0123456789", min_size=11, max_size=11))
def test_verhoeff_check_digit_roundtrip(partial):
    full = partial + verhoeff_check_digit(partial)
    assert verhoeff_valid(full)
    # Verhoeff catches every single-digit substitution.
    flipped = full[:3] + str((int(full[3]) + 1) % 10) + full[4:]
    assert not verhoeff_valid(flipped)


def test_card_rules():
    assert is_card("4111111111111111")
    assert not is_card("4111111111111112")          # bad Luhn
    assert not is_card("0000000000000000")          # Luhn-valid but degenerate
    assert not is_card("411111111111")              # too short


def test_aadhaar_rules():
    good = "23456789012"[:11]
    good += verhoeff_check_digit(good)
    assert is_aadhaar(good)
    bad_lead = "1" + good[1:]
    assert not is_aadhaar(bad_lead[:11] + verhoeff_check_digit(bad_lead[:11]))   # cannot start 0/1
    assert not is_aadhaar(good[:-1] + str((int(good[-1]) + 1) % 10))


def test_pan_rules():
    assert is_pan("ABCPE1234F")
    assert not is_pan("ABCXE1234F")                 # X is not a holder type
    assert not is_pan("ABCPE12345")


@given(st.text(max_size=40), st.integers(0, 6))
def test_mask_is_length_preserving(s, keep):
    m = mask_digits(s, keep_last=keep)
    assert len(m) == len(s)
    assert sum(c.isdigit() for c in m) <= keep


# ---------------------------------------------------------------- extraction
def test_extract_money_percent_dates():
    kinds = {(v.kind, v.value) for v in extract_values(normalize("EMI of Rs 5,120 at 14.5% due on 5th Dec").text)}
    assert ("money", 5120) in kinds
    assert ("percent", 14.5) in kinds
    assert ("date", (5, 12, None)) in kinds


def test_indian_grouping_and_long_ids_skipped():
    vals = [v.value for v in extract_values(normalize("outstanding 1,45,230 and account 123456789012").text)]
    assert 145230 in vals
    assert 123456789012 not in vals


def test_parse_expected_date():
    assert parse_expected_date("2026-12-05")[:2] == (5, 12)
