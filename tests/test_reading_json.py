import contextlib
import copy
import io
import json
import unittest
from typing import Any
from unittest.mock import patch

import numpy as np

from homr.model import MultiStaff, Staff, StaffPoint
from homr.reading_json import build_reading, chosen_probability, line_prefix, to_line
from homr.staff_parsing import parse_staffs
from homr.transformer.vocabulary import EncodedSymbol
from homr.type_definitions import NDArray


def make_staff(number: float) -> Staff:
    """A staff 40 high and 200 wide, at 100 * number."""
    y_points = [10 * i + 100 * number for i in range(5)]
    return Staff([StaffPoint(0.0, y_points, 0), StaffPoint(200.0, y_points, 1)])


def make_row(*numbers: float) -> MultiStaff:
    return MultiStaff([make_staff(n) for n in numbers], [])


def make_symbol(
    rhythm: str,
    xy: tuple[float, float] | None = None,
    probabilities: dict[str, float] | None = None,
) -> EncodedSymbol:
    symbol = EncodedSymbol(rhythm, pitch="C4")
    symbol.image_coordinates = xy
    symbol.probabilities = probabilities
    return symbol


def shift_and_scale(point: tuple[float, float]) -> tuple[float, float]:
    return point[0] * 2 + 10, point[1] * 3 - 5


def flip_x(point: tuple[float, float]) -> tuple[float, float]:
    return -point[0], point[1]


class TestChosenProbability(unittest.TestCase):
    def test_two_equal_logits(self) -> None:
        self.assertEqual(0.5, chosen_probability(np.array([[1.0, 1.0]])))

    def test_matches_softmax(self) -> None:
        logits = np.array([[2.0, 1.0, 0.1, -3.0]])
        expected = np.exp(logits).max() / np.exp(logits).sum()
        self.assertEqual(round(float(expected), 4), chosen_probability(logits))

    def test_large_logits_do_not_overflow(self) -> None:
        self.assertEqual(1.0, chosen_probability(np.array([[1000.0, 0.0, -1000.0]])))
        self.assertEqual(0.5, chosen_probability(np.array([[1000.0, 1000.0]])))

    def test_very_negative_logits(self) -> None:
        self.assertEqual(0.5, chosen_probability(np.array([[-1000.0, -1000.0]])))

    def test_fp16_input(self) -> None:
        logits = np.array([[6.0, 1.0, 0.5]], dtype=np.float16)
        value = chosen_probability(logits)
        self.assertEqual(
            round(float(np.exp(6.0) / (np.exp(6.0) + np.exp(1.0) + np.exp(0.5))), 4), value
        )
        self.assertEqual(1.0, chosen_probability(np.array([[60000.0, 0.0]], dtype=np.float16)))

    def test_returns_python_float_rounded_to_four_decimals(self) -> None:
        value = chosen_probability(np.array([[0.3, 0.1, 0.0]], dtype=np.float32))
        self.assertIs(float, type(value))
        self.assertEqual(round(value, 4), value)

    def test_uniform_logits(self) -> None:
        logits = np.array([[0.5, 0.5, 0.5, 0.5]])
        self.assertEqual(0.25, chosen_probability(logits))


class TestBuildReading(unittest.TestCase):
    def test_orders_by_system_then_staff(self) -> None:
        a, b, c = make_staff(0), make_staff(1), make_staff(2)
        entries = [
            (1, 0, 0, c, [make_symbol("note_4")]),
            (0, 1, 1, b, [make_symbol("note_8")]),
            (0, 0, 0, a, [make_symbol("note_2")]),
        ]

        reading = build_reading(entries, False, lambda p: p)

        self.assertEqual(2, reading["version"])
        self.assertEqual(
            [(0, 0), (0, 1), (1, 0)], [(s["system"], s["staff"]) for s in reading["staffs"]]
        )
        self.assertEqual([0, 1, 0], [s["part"] for s in reading["staffs"]])
        self.assertEqual(
            ["note_2", "note_8", "note_4"], [s["tokens"][0]["rhythm"] for s in reading["staffs"]]
        )

    def test_box_is_mapped_through_the_mapping(self) -> None:
        reading = build_reading([(0, 0, 0, make_staff(1), [])], False, shift_and_scale)

        # Staff spans x 0..200 and y 100..140
        self.assertEqual([10, 295, 410, 415], reading["staffs"][0]["box"])

    def test_box_is_bounding_box_of_a_mirrored_mapping(self) -> None:
        reading = build_reading([(0, 0, 0, make_staff(1), [])], False, flip_x)

        self.assertEqual([-200, 100, 0, 140], reading["staffs"][0]["box"])

    def test_box_values_are_ints(self) -> None:
        reading = build_reading(
            [(0, 0, 0, make_staff(1), [])], False, lambda p: (p[0] / 3, p[1] / 7)
        )

        self.assertTrue(all(type(v) is int for v in reading["staffs"][0]["box"]))

    def test_token_fields(self) -> None:
        symbol = EncodedSymbol(
            "note_8", "D5", "#", "staccato", "slurStart", "upper", coordinates=(1.0, 2.0)
        )
        symbol.image_coordinates = (10.4, 20.6)
        symbol.probabilities = {"rhythm": 0.9, "pitch": 0.8, "lift": 1.0}

        reading = build_reading([(0, 0, 0, make_staff(0), [symbol])], False, lambda p: p)

        self.assertEqual(
            {
                "rhythm": "note_8",
                "pitch": "D5",
                "lift": "#",
                "articulation": "staccato",
                "slur": "slurStart",
                "position": "upper",
                "xy": [10, 21],
                "p": {"rhythm": 0.9, "pitch": 0.8, "lift": 1.0},
            },
            reading["staffs"][0]["tokens"][0],
        )

    def test_missing_coordinates_and_probabilities_are_null(self) -> None:
        reading = build_reading(
            [(0, 0, 0, make_staff(0), [make_symbol("clef_G2")])], False, lambda p: p
        )

        token = reading["staffs"][0]["tokens"][0]
        self.assertIsNone(token["xy"])
        self.assertIsNone(token["p"])

    def test_voices_absent_when_not_given(self) -> None:
        self.assertNotIn("voices", build_reading([], False, lambda p: p))

    def test_voices_in_order_with_newlines(self) -> None:
        voices = [
            [make_symbol("clef_G2"), make_symbol("note_4"), EncodedSymbol("newline")],
            [make_symbol("note_8")],
        ]

        reading = build_reading([], False, lambda p: p, voices)

        self.assertEqual(
            [["clef_G2", "note_4", "newline"], ["note_8"]],
            [[t["rhythm"] for t in voice] for voice in reading["voices"]],
        )

    def test_voices_carry_p_and_xy_of_copies_and_null_for_fresh_symbols(self) -> None:
        original = make_symbol("note_4", (1.4, 2.0), {"rhythm": 0.5, "pitch": 0.5, "lift": 1.0})
        copied = copy.copy(original)
        fresh = EncodedSymbol("chord")

        reading = build_reading([], False, lambda p: p, [[copied, fresh]])

        first, second = reading["voices"][0]
        self.assertEqual([1, 2], first["xy"])
        self.assertEqual({"rhythm": 0.5, "pitch": 0.5, "lift": 1.0}, first["p"])
        self.assertIsNone(second["xy"])
        self.assertIsNone(second["p"])

    def test_fallback_flag(self) -> None:
        self.assertFalse(build_reading([], False, lambda p: p)["fallback"])
        self.assertTrue(build_reading([], True, lambda p: p)["fallback"])

    def test_probabilities_are_copied(self) -> None:
        symbol = make_symbol("note_4", probabilities={"rhythm": 0.5, "pitch": 0.5, "lift": 0.5})
        reading = build_reading([(0, 0, 0, make_staff(0), [symbol])], False, lambda p: p)
        reading["staffs"][0]["tokens"][0]["p"]["rhythm"] = 0.1
        self.assertEqual({"rhythm": 0.5, "pitch": 0.5, "lift": 0.5}, symbol.probabilities)


class TestToLine(unittest.TestCase):
    def test_single_line_round_trip(self) -> None:
        symbol = make_symbol("note_4", (1.0, 2.0), {"rhythm": 0.5, "pitch": 0.25, "lift": 1.0})
        reading = build_reading([(0, 0, 0, make_staff(0), [symbol])], True, lambda p: p)

        line = to_line(reading)

        self.assertNotIn("\n", line)
        self.assertNotIn(" ", line)
        self.assertEqual(reading, json.loads(line))


def _fake_parse_staff_image(
    debug: object,
    index: int,
    staff: Staff,
    image: NDArray,
    regions: object,
    config: object,
    page_to_input_image: object,
) -> list[EncodedSymbol]:
    # Every staff reads a clef and a note whose pitch tells which call it was
    symbols = [make_symbol("clef_G2"), make_symbol("note_4", (float(index), 1.0))]
    symbols[1].pitch = f"call{index}"
    return symbols


def _key(voices: Any) -> list[list[tuple[str, str, str]]]:
    def get(t: Any, name: str) -> str:
        return str(t[name] if isinstance(t, dict) else getattr(t, name))

    return [[(get(t, "rhythm"), get(t, "pitch"), get(t, "lift")) for t in v] for v in voices]


class TestParseStaffsHook(unittest.TestCase):
    def _run(self, rows: list[MultiStaff]) -> tuple[list[list[EncodedSymbol]], list[str]]:
        stderr = io.StringIO()
        with (
            patch("homr.staff_parsing.parse_staff_image", _fake_parse_staff_image),
            contextlib.redirect_stderr(stderr),
        ):
            voices = parse_staffs(None, rows, np.zeros((10, 10)), None)  # type: ignore[arg-type]
        lines = [x for x in stderr.getvalue().splitlines() if x.startswith(line_prefix + " ")]
        return voices, lines

    def test_emits_one_line_with_system_structure(self) -> None:
        rows = [make_row(0, 1), make_row(2, 3)]

        voices, lines = self._run(rows)

        self.assertEqual(2, len(voices))
        self.assertEqual(1, len(lines))
        reading = json.loads(lines[0][len(line_prefix) + 1 :])
        self.assertFalse(reading["fallback"])
        self.assertEqual(
            [(0, 0, 0), (0, 1, 1), (1, 0, 0), (1, 1, 1)],
            [(s["system"], s["staff"], s["part"]) for s in reading["staffs"]],
        )
        # Reading order is voice by voice, the staff index keeps the system order
        self.assertEqual(
            ["call0", "call2", "call1", "call3"],
            [s["tokens"][1]["pitch"] for s in reading["staffs"]],
        )
        self.assertEqual("clef_G2", reading["staffs"][0]["tokens"][0]["rhythm"])
        self.assertEqual(2, reading["version"])
        self.assertEqual(_key(voices), _key(reading["voices"]))
        # Cleanup adds the newline per system, which the raw staffs don't have
        self.assertNotIn("newline", [t["rhythm"] for s in reading["staffs"] for t in s["tokens"]])
        self.assertIn("newline", [t["rhythm"] for t in reading["voices"][0]])

    def test_fallback_keeps_the_original_system_indices(self) -> None:
        # A grand staff followed by two systems of one staff, the layout can't be assigned
        rows = [make_row(0, 1), make_row(2), make_row(3)]

        with patch("homr.staff_parsing._assign_parts", return_value=None):
            voices, lines = self._run(rows)

        self.assertEqual(1, len(lines))
        reading = json.loads(lines[0][len(line_prefix) + 1 :])
        self.assertEqual(_key(voices), _key(reading["voices"]))
        self.assertTrue(reading["fallback"])
        self.assertEqual(
            [(0, 0), (0, 1), (1, 0), (2, 0)],
            [(s["system"], s["staff"]) for s in reading["staffs"]],
        )
        self.assertEqual([0, 0, 0, 0], [s["part"] for s in reading["staffs"]])

    def test_hidden_staffs_keep_their_origin(self) -> None:
        rows = [make_row(0, 1), make_row(2), make_row(3, 4)]

        with patch("homr.staff_parsing._assign_parts", return_value=[(0, 1), (1,), (0, 1)]):
            _, lines = self._run(rows)

        reading = json.loads(lines[0][len(line_prefix) + 1 :])
        self.assertFalse(reading["fallback"])
        self.assertEqual(
            [(0, 0, 0), (0, 1, 1), (1, 0, 1), (2, 0, 0), (2, 1, 1)],
            [(s["system"], s["staff"], s["part"]) for s in reading["staffs"]],
        )
