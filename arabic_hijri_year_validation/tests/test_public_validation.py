"""Public API, reporting and preservation regressions using synthetic records."""
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from collections import Counter
from unittest.mock import patch

import validate_years as validator

ROOT = Path(__file__).resolve().parents[1]
A = validator.ARABIC_FIELD
D = validator.DIGITS_FIELD
I = validator.ID_FIELD
S = validator.STATUS_FIELD


class PublicValidationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary.name)
        self.input = self.directory / 'input.json'
        self.output = self.directory / 'checked.json'
        self.incorrect = self.directory / 'incorrect.csv'
        self.no_year = self.directory / 'no_year.csv'
        self.audit = self.directory / 'audit.csv'
        self.summary = self.directory / 'summary.json'

    def tearDown(self):
        self.temporary.cleanup()

    def run_corpus(self, data=None, references=None, chunk_size=7):
        if data is not None:
            self.input.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8-sig')
        return validator.validate_corpus(
            self.input, self.output, self.incorrect, self.no_year, self.summary,
            references, progress_every=0, audit_path=self.audit, chunk_size=chunk_size,
        )

    def read_csv(self, path):
        with path.open(encoding='utf-8-sig', newline='') as handle:
            return list(csv.DictReader(handle))

    def outputs_exist(self):
        return any(path.exists() for path in (
            self.output, self.incorrect, self.no_year, self.audit, self.summary))

    def test_statuses_and_only_status_assignment(self):
        items = [
            {I: 'ok', A: 'سنة اثنتين ومائة', D: '102', 'other': [True, None, 3, 'نصّ']},
            {I: 'mismatch', A: 'سنة اثنتين ومائة', D: '202', S: 'existing-status'},
            {I: 'null', A: None, D: '999'},
            {I: 'age', A: 'عمره خمسون سنة', D: '50'},
            {I: 'missing'},
        ]
        corpus = {'record/~1': {'txt': 'synthetic text', 'ann': {'monetary_info': items}}, 'metadata': {'value': 7}}
        self.input.write_text(json.dumps(corpus, ensure_ascii=False), encoding='utf-8-sig')
        original = self.input.read_bytes()
        summary = self.run_corpus(chunk_size=1)
        expected = copy.deepcopy(corpus)
        for item, status in zip(expected['record/~1']['ann']['monetary_info'], ('True', 'False', 'null', 'no_year', 'no_year')):
            item[S] = status
        actual = json.loads(self.output.read_text(encoding='utf-8'))
        self.assertEqual(actual, expected)
        self.assertEqual(list(actual), list(corpus))
        self.assertEqual(self.input.read_bytes(), original)
        self.assertEqual(summary['status_counts'], {'True': 1, 'False': 1, 'null': 1, 'no_year': 2})
        self.assertEqual(len(self.read_csv(self.audit)), 5)
        self.assertEqual(len(self.read_csv(self.incorrect)), 1)
        self.assertEqual(len(self.read_csv(self.no_year)), 2)
        self.assertTrue(self.read_csv(self.audit)[0]['json_pointer'].startswith('/record~1~01/ann/monetary_info/'))

    def test_target_numeric_format(self):
        engine = validator.YearValidator()
        for value in (165, '165', '0165', ' 165 '):
            self.assertEqual(engine.check({A: 'سنة 165', D: value}).status, 'True')
        for value in (True, 165.0, '+165', '١٦٥', '165,166', [165], '165.0', '0', None):
            self.assertEqual(engine.check({A: 'سنة 165', D: value}).status, 'False')

    def test_range_endpoints_remain_candidates_under_tolerant_comparison(self):
        engine = validator.YearValidator()
        for target in ('191', '200'):
            self.assertEqual(engine.check({A: '- الطبقة العشرون 191- 200 ه V04P1025 tab20', D: target}).status, 'True')
        near = engine.check({A: '- الطبقة العشرون 191- 200 ه V04P1025 tab20', D: '195'})
        self.assertEqual(near.status, 'True')
        self.assertEqual(near.accepted_years, (191, 200))
        self.assertEqual(near.reason, 'accepted_within_year_tolerance')
        self.assertEqual(engine.check({A: 'سنة 191 إلى 250', D: '220'}).status, 'False')
        self.assertEqual(engine.check({A: 'سنة خمس أو ست وسبعمائة', D: '706'}).status, 'True')

    def test_reference_basis_and_phrase_guard_are_audited(self):
        data = json.loads((ROOT / 'examples/sample_corpus.json').read_text(encoding='utf-8'))
        summary = self.run_corpus(data, ROOT / 'examples/sample_approved_exceptions.json')
        rows = {row[I]: row for row in self.read_csv(self.audit)}
        self.assertEqual(rows['demo.001']['validation_basis'], 'numeric_rule')
        self.assertEqual(rows['demo.006']['validation_basis'], 'period_convention')
        self.assertEqual(rows['demo.007']['validation_basis'], 'approved_reference')
        self.assertEqual(rows['demo.007'][S], 'True')
        self.assertEqual(rows['demo.007']['comparison_basis'], 'exact_match')
        self.assertEqual(rows['demo.011']['validation_basis'], 'approved_non_year_marker')
        self.assertEqual(rows['demo.011'][S], 'no_year')
        self.assertEqual(rows['demo.011']['comparison_basis'], 'not_accepted')
        self.assertEqual(summary['status_counts'], {'True': 21, 'False': 8, 'null': 2, 'no_year': 2})
        self.assertEqual(summary['true_counts_by_basis']['approved_reference'], 1)
        self.assertEqual(summary['reference_usage_counts']['matched_year_references'], 1)
        self.assertEqual(summary['reference_usage_counts']['matched_non_year_markers'], 1)
        engine = validator.YearValidator(ROOT / 'examples/sample_approved_exceptions.json')
        changed = engine.check({I: 'demo.007', A: 'سنة 500', D: '-500'})
        self.assertEqual(changed.status, 'False')
        self.assertEqual(changed.accepted_years, (500,))

    def test_no_reference_ledger_is_loaded_implicitly(self):
        result = validator.YearValidator().check({I: 'demo.007', A: 'سنة 137 للمسيح', D: '-500'})
        self.assertEqual(result.status, 'no_year')
        self.assertEqual(result.accepted_years, ())

    def test_sample_counts_without_reference_ledger(self):
        data = json.loads((ROOT / 'examples/sample_corpus.json').read_text(encoding='utf-8'))
        summary = self.run_corpus(data)
        rows = {row[I]: row for row in self.read_csv(self.audit)}
        self.assertEqual(summary['items_checked'], 33)
        self.assertEqual(summary['status_counts'], {'True': 21, 'False': 8, 'null': 2, 'no_year': 2})
        self.assertEqual(summary['comparison_basis_counts'], {
            'exact_match': 8, 'within_year_tolerance': 4, 'omitted_century': 7,
            'omitted_century_and_decade': 2, 'not_accepted': 12,
        })
        self.assertEqual(rows['demo.007'][S], 'no_year')
        self.assertEqual(rows['demo.011'][S], 'True')
        self.assertEqual(rows['demo.029']['comparison_basis'], 'within_year_tolerance')
        self.assertEqual(rows['demo.030']['comparison_basis'], 'not_accepted')
        self.assertEqual(summary['true_counts_by_basis']['approved_reference'], 0)

    def test_summary_checksums_and_portable_metadata(self):
        data = [{I: 'one', A: 'سنة 165', D: '165'}]
        summary = self.run_corpus(data)
        self.assertEqual(summary['input_sha256'], hashlib.sha256(self.input.read_bytes()).hexdigest())
        self.assertEqual(summary['code_sha256'], hashlib.sha256(Path(validator.__file__).read_bytes()).hexdigest())
        self.assertEqual(summary['input_file'], 'input.json')
        self.assertEqual(summary['validator_version'], validator.__version__)
        self.assertEqual(summary['output_files']['checked_json']['sha256'], hashlib.sha256(self.output.read_bytes()).hexdigest())
        self.assertNotIn(str(self.directory), self.summary.read_text())
        self.assertIsNone(summary['approved_exception_file'])

    def test_exact_decimals_preserved_in_json_and_csv(self):
        raw = '[{"monetary_item_id":"float","year_of_transaction_final_Arabic":"سنة 165","year_of_transaction_final_in_digits":1e400,"other":[0.123456789012345678901,-0.0,2.3400,1e-4000]}]'
        self.input.write_text(raw, encoding='utf-8')
        self.run_corpus(chunk_size=1)
        result = self.output.read_text()
        for token in ('1e400', '0.123456789012345678901', '-0.0', '2.3400', '1e-4000'):
            self.assertIn(token, result)
        self.assertEqual(self.read_csv(self.incorrect)[0][D], '1e400')
        self.assertEqual(self.input.read_text(), raw)

    def test_duplicate_ids_are_reported_and_both_occurrences_checked(self):
        items = [{I: 'same', A: 'سنة 165', D: '165'}, {I: 'same', A: 'سنة 180', D: '165'}]
        summary = self.run_corpus(items)
        self.assertEqual(summary['duplicate_id_occurrences'], 1)
        self.assertEqual([row[S] for row in self.read_csv(self.audit)], ['True', 'False'])

    def assert_json_values_and_types(self, actual, expected):
        self.assertIs(type(actual), type(expected))
        if isinstance(expected, dict):
            self.assertEqual(list(actual), list(expected))
            for key in expected:
                self.assert_json_values_and_types(actual[key], expected[key])
        elif isinstance(expected, list):
            self.assertEqual(len(actual), len(expected))
            for actual_member, expected_member in zip(actual, expected):
                self.assert_json_values_and_types(actual_member, expected_member)
        else:
            self.assertEqual(actual, expected)

    def test_tolerant_audit_preserves_values_and_separates_comparison_from_provenance(self):
        # Literal expectations exercise the public behavior through real Arabic.
        # Columns: ID, text, stored value, status, comparison basis, candidates.
        cases = [
            ('exact', 'سنة 165', '165', 'True', 'exact_match', [165]),
            ('near', 'سنة 165', '179', 'True', 'within_year_tolerance', [165]),
            ('near_int', 'سنة 165', 151, 'True', 'within_year_tolerance', [165]),
            ('short', 'سنة ست وخمسين', '756', 'True', 'omitted_century', [56]),
            ('short_near', 'سنة خمسين', 756, 'True', 'omitted_century', [50]),
            ('alternatives', 'سنة تسع وعشرين أو ست وخمسين', '00756', 'True', 'omitted_century', [29, 56]),
            ('alternatives_near', 'سنة تسع وعشرين أو خمسين', '756', 'True', 'omitted_century', [29, 50]),
            ('mixed', 'سنة أربع أو تسعين', '94', 'True', 'within_year_tolerance', [4, 90]),
            ('one_three', 'سنة سبع', '367', 'True', 'omitted_century_and_decade', [7]),
            ('one_four', 'سنة سبع', 1127, 'True', 'omitted_century_and_decade', [7]),
            ('one_short', 'سنة ثمان', '107', 'True', 'omitted_century', [8]),
            ('negative', 'قبل الهجرة بثلاث وخمسين سنة', '-39', 'True', 'within_year_tolerance', [-53]),
            ('cross_sign', 'سنة سبع قبل الهجرة', '7', 'True', 'within_year_tolerance', [-7]),
            ('period', 'القرن السادس', '614', 'True', 'within_year_tolerance', [600]),
            ('limit', 'سنة 165', '180', 'False', 'not_accepted', [165]),
            ('suffix_limit', 'سنة إحدى وأربعين', '756', 'False', 'not_accepted', [41]),
            ('last_digit', 'سنة ثمان', '367', 'False', 'not_accepted', [8]),
            ('five_digits', 'سنة سبع', '10067', 'False', 'not_accepted', [7]),
            ('multiple_ones', 'سنة سبع أو ثمان', '367', 'False', 'not_accepted', [7, 8]),
            ('bad_float', 'سنة 165', 165.0, 'False', 'not_accepted', [165]),
            ('bad_bool', 'سنة سبع', True, 'False', 'not_accepted', [7]),
            ('null', None, None, 'null', 'not_accepted', []),
            ('age', 'عمره خمسون سنة', '50', 'no_year', 'not_accepted', []),
        ]
        items = [{I: item_id, A: text, D: stored, S: False,
                  'unrelated': {'values': [None, True, 1, 0.125, 'نص']}}
                 for item_id, text, stored, _, _, _ in cases]
        corpus = [
            {'ann': {'monetary_info': items}, 'other_annotation': {'keep': [1, 'a']}},
            None, 'unrelated scalar', {'metadata': [False, 3.0]},
        ]
        self.input.write_text(json.dumps(corpus, ensure_ascii=False), encoding='utf-8-sig')
        original_bytes = self.input.read_bytes()
        summary = self.run_corpus(chunk_size=1)
        expected = copy.deepcopy(corpus)
        for item, case in zip(expected[0]['ann']['monetary_info'], cases):
            item[S] = case[3]
        self.assert_json_values_and_types(json.loads(self.output.read_text()), expected)
        self.assertEqual(self.input.read_bytes(), original_bytes)
        rows = self.read_csv(self.audit)
        self.assertEqual(len(rows), len(cases))
        for row, (item_id, _, _, status, comparison, candidates) in zip(rows, cases):
            self.assertEqual(row[I], item_id)
            self.assertEqual(row[S], status)
            self.assertEqual(row['comparison_basis'], comparison)
            self.assertEqual(json.loads(row['accepted_hijri_years']), candidates)
            expected_basis = ('period_convention' if item_id == 'period' else
                              'not_assessed' if item_id == 'null' else 'numeric_rule')
            self.assertEqual(row['validation_basis'], expected_basis)
        self.assertEqual({row[I] for row in self.read_csv(self.incorrect)},
                         {case[0] for case in cases if case[3] == 'False'})
        self.assertEqual([row[I] for row in self.read_csv(self.no_year)], ['age'])
        self.assertEqual(summary['comparison_basis_counts'], dict(Counter(case[4] for case in cases)))
        self.assertEqual(summary['true_counts_by_comparison_basis'],
                         dict(Counter(case[4] for case in cases if case[3] == 'True')))
        self.assertEqual(summary['schema_version'], '2.0')
        policy = summary['comparison_policy']
        self.assertEqual(policy['version'], validator.COMPARISON_RULES_VERSION)
        self.assertEqual(policy['comparison_order'], [
            'exact_match', 'within_year_tolerance', 'omitted_century', 'omitted_century_and_decade'])
        self.assertEqual(policy['full_year_difference_exclusive_limit'], 15)
        self.assertTrue(policy['full_year_difference_uses_signed_values'])
        self.assertFalse(policy['same_sign_required_for_full_year_tolerance'])
        self.assertEqual(policy['omitted_century']['candidate_minimum'], 1)
        self.assertEqual(policy['omitted_century']['candidate_maximum'], 99)
        self.assertFalse(policy['omitted_century']['wraparound'])
        self.assertEqual(policy['omitted_century_and_decade']['stored_maximum'], 9999)
        self.assertTrue(policy['omitted_century_and_decade']['exactly_one_candidate'])

    def test_reference_rule_name_cannot_disguise_exact_comparison(self):
        ledger = {'item_references': {'collision': {
            'match_year_of_transaction_final_Arabic': 'سنة 165',
            'accepted_hijri_years': [165],
            'rule': 'accepted_omitted_century',
            'reason': 'Synthetic regression: this free-text rule name is deliberately misleading.',
        }}}
        path = self.directory / 'reference.json'
        path.write_text(json.dumps(ledger, ensure_ascii=False), encoding='utf-8')
        data = [{I: 'collision', A: 'سنة 165', D: stored} for stored in ('165', '179', '180')]
        summary = self.run_corpus(data, path)
        rows = self.read_csv(self.audit)
        self.assertEqual([row['comparison_basis'] for row in rows],
                         ['exact_match', 'within_year_tolerance', 'not_accepted'])
        self.assertEqual([row['validation_basis'] for row in rows], ['approved_reference'] * 3)
        self.assertEqual(rows[0]['reason'], 'accepted_omitted_century')
        self.assertEqual(summary['true_counts_by_comparison_basis'], {
            'exact_match': 1, 'within_year_tolerance': 1,
            'omitted_century': 0, 'omitted_century_and_decade': 0,
        })

    def test_fasl_phrase_accepts_600_and_rejects_650(self):
        phrase = 'الفصل الثاني من القرن السادس'
        items = [
            {I: 'period_600', A: phrase, D: '600', 'unrelated': [None, 3.0]},
            {I: 'period_650', A: phrase, D: '650', S: 'existing-status'},
            {I: 'explicit_650', A: 'سنة ستمائة وخمسين', D: '650'},
        ]
        self.input.write_text(json.dumps(items, ensure_ascii=False), encoding='utf-8-sig')
        source_bytes = self.input.read_bytes()
        summary = self.run_corpus(chunk_size=1)
        expected = copy.deepcopy(items)
        for item, status in zip(expected, ('True', 'False', 'True')):
            item[S] = status
        self.assert_json_values_and_types(json.loads(self.output.read_text()), expected)
        self.assertEqual(self.input.read_bytes(), source_bytes)
        self.assertEqual(summary['status_counts'], {'True': 2, 'False': 1, 'null': 0, 'no_year': 0})
        rows = self.read_csv(self.audit)
        self.assertEqual([json.loads(row['accepted_hijri_years']) for row in rows],
                         [[600], [600], [650]])
        self.assertEqual([row['comparison_basis'] for row in rows],
                         ['exact_match', 'not_accepted', 'exact_match'])
        self.assertEqual([row['validation_basis'] for row in rows],
                         ['period_convention', 'period_convention', 'numeric_rule'])
        self.assertEqual([row[I] for row in self.read_csv(self.incorrect)], ['period_650'])
        self.assertEqual(self.read_csv(self.no_year), [])

    def test_invalid_late_json_does_not_publish_outputs(self):
        self.input.write_text('[{"year_of_transaction_final_Arabic":"سنة 165","year_of_transaction_final_in_digits":"165"},broken]', encoding='utf-8')
        with self.assertRaises(ValueError):
            self.run_corpus()
        self.assertFalse(self.outputs_exist())

    def test_duplicate_json_keys_are_rejected(self):
        self.input.write_text('[{"year_of_transaction_final_Arabic":"سنة 165","year_of_transaction_final_Arabic":"سنة 166","year_of_transaction_final_in_digits":"165"}]', encoding='utf-8')
        with self.assertRaises(ValueError):
            self.run_corpus()
        self.assertFalse(self.outputs_exist())

    def test_existing_outputs_and_dangling_symlinks_are_not_used(self):
        self.output.write_text('existing output')
        with self.assertRaises(FileExistsError):
            self.run_corpus([{A: 'سنة 165', D: '165'}])
        self.assertEqual(self.output.read_text(), 'existing output')
        self.output.unlink()
        if not hasattr(os, 'symlink'):
            self.skipTest('Symlinks unavailable on this platform')
        try:
            self.output.symlink_to(self.directory / 'missing-target')
        except OSError:
            self.skipTest('Symlink creation not permitted on this platform')
        with self.assertRaises(FileExistsError):
            self.run_corpus()
        self.assertTrue(self.output.is_symlink())
        self.assertFalse((self.directory / 'missing-target').exists())

    def test_publication_failure_rolls_back_completed_outputs(self):
        original_publish = validator._publish_new_file
        destinations = {self.output, self.incorrect, self.no_year, self.audit, self.summary}
        published_count = [0]
        def fail_third_publication(temporary, destination):
            if Path(destination) in destinations:
                published_count[0] += 1
                if published_count[0] == 3:
                    raise OSError('Injected publication failure')
            return original_publish(temporary, destination)
        with patch.object(validator, '_publish_new_file', fail_third_publication):
            with self.assertRaisesRegex(OSError, 'Injected publication failure'):
                self.run_corpus([{A: 'سنة 165', D: '165'}])
        self.assertFalse(self.outputs_exist())
        self.assertFalse(list(self.directory.glob('.year-validator-*')))

    def test_reference_schema_rejects_duplicate_keys_and_conflicting_tables(self):
        path = self.directory / 'reference.json'
        path.write_text('{"item_references":{},"item_references":{}}', encoding='utf-8')
        with self.assertRaises(ValueError):
            validator.YearValidator(path)
        entry = {'match_year_of_transaction_final_Arabic': 'سنة 15', 'accepted_hijri_years': [315]}
        path.write_text(json.dumps({'item_references': {'demo': entry}, 'confirmed_non_year_markers': {'demo': entry}}), encoding='utf-8')
        with self.assertRaises(ValueError):
            validator.YearValidator(path)


if __name__ == '__main__':
    unittest.main()
