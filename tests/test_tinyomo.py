'''
Tests of tinyomo. Run from the repository root with

	python -m unittest discover -s tests

They only need pandas and numpy.
'''
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import tinyomo as to


def write_csv(folder, name, text):
	with open(os.path.join(folder, name + '.csv'), 'w') as f:
		f.write(text)


class InputFolder(unittest.TestCase):
	'''A temporary input folder with two sets, REGION (A, B) and YEAR (2020, 2030).'''

	def setUp(self):
		self._tmp = tempfile.TemporaryDirectory()
		self.path = self._tmp.name
		write_csv(self.path, 'REGION', 'REGION\nA\nB\n')
		write_csv(self.path, 'YEAR', 'YEAR\n2020\n2030\n')

	def tearDown(self):
		self._tmp.cleanup()

	def sets(self):
		sets = to.Sets(InputPath=self.path)
		region = to.Set(SetName='REGION', SetsGroup=sets)
		year = to.Set(SetName='YEAR', SetsGroup=sets)
		return sets, region, year


class TestLoaderErrors(InputFolder):

	def test_param_from_file(self):
		write_csv(self.path, 'Demand', 'REGION,YEAR,Demand\nA,2020,1.5\nB,2030,2\n')
		sets, region, year = self.sets()
		params = to.Params(InputPath=self.path, SetsGroup=sets)
		demand = to.Param(region, year, default=0, ParamName='Demand', ParamsGroup=params)
		self.assertEqual(demand.get_value('A', 2020), 1.5)
		self.assertEqual(demand.get_value('B', 2030), 2)
		self.assertEqual(demand.get_value('A', 2030), 0)

	def test_missing_param_file_gives_default_values(self):
		sets, region, year = self.sets()
		params = to.Params(InputPath=self.path, SetsGroup=sets)
		with redirect_stdout(StringIO()) as out:
			demand = to.Param(region, year, default=7, ParamName='Demand', ParamsGroup=params)
		self.assertEqual(demand.get_value('A', 2020), 7)
		self.assertIn('Demand', out.getvalue())

	def test_wrongly_cased_param_file_is_an_error(self):
		# On Linux demand.csv is not found for Demand; the Param must not silently use its defaults.
		write_csv(self.path, 'demand', 'REGION,YEAR,Demand\nA,2020,1.5\n')
		sets, region, year = self.sets()
		params = to.Params(InputPath=self.path, SetsGroup=sets)
		with self.assertRaises(FileNotFoundError) as cm:
			to.Param(region, year, default=0, ParamName='Demand', ParamsGroup=params)
		self.assertIn('demand.csv', str(cm.exception))

	def test_unreadable_param_file_is_an_error(self):
		write_csv(self.path, 'Demand', '')  # empty file: pandas cannot read it
		sets, region, year = self.sets()
		params = to.Params(InputPath=self.path, SetsGroup=sets)
		with self.assertRaises(RuntimeError) as cm:
			to.Param(region, year, default=0, ParamName='Demand', ParamsGroup=params)
		self.assertIn('Demand', str(cm.exception))

	def test_wrongly_cased_set_file_is_an_error(self):
		write_csv(self.path, 'technology', 'TECHNOLOGY\nx\n')
		sets = to.Sets(InputPath=self.path)
		with self.assertRaises(FileNotFoundError):
			to.Set(SetName='TECHNOLOGY', SetsGroup=sets)

	def test_missing_set_file_leaves_the_set_out(self):
		sets = to.Sets(InputPath=self.path)
		with redirect_stdout(StringIO()):
			to.Set(SetName='TECHNOLOGY', SetsGroup=sets)
		self.assertNotIn('TECHNOLOGY', sets.all_sets)


class TestParamLoader(InputFolder):
	'''_rows_in_sets() must give the same rows, columns, order and dtypes as merging the input data into
	the structure of all index combinations (_prepare_df_structure), which it replaces.'''

	def check_same_as_merge(self, csv_text, default=0):
		write_csv(self.path, 'P', csv_text)
		sets, region, year = self.sets()
		data = to.pd.read_csv(os.path.join(self.path, 'P.csv')).drop_duplicates()
		columns, index_sets = to._param_index_columns((region, year))
		merged = to._prepare_df_structure((region, year)).merge(data, how='left').dropna()
		fast = to._rows_in_sets(data, columns, index_sets).dropna()
		# The structure's index columns have dtype object (same values); the value column must match exactly.
		to.pd.testing.assert_frame_equal(fast.reset_index(drop=True), merged.reset_index(drop=True), check_dtype=False)
		self.assertEqual(fast['P'].dtype, merged['P'].dtype)
		params = to.Params(InputPath=self.path, SetsGroup=sets)
		param = to.Param(region, year, default=default, ParamName='P', ParamsGroup=params)
		return param

	def test_complete_data_in_other_order(self):
		self.check_same_as_merge('REGION,YEAR,P\nB,2030,4\nA,2030,2\nB,2020,3\nA,2020,1\n')

	def test_incomplete_integer_data_becomes_float(self):
		param = self.check_same_as_merge('REGION,YEAR,P\nB,2030,4\nA,2020,1\n')
		self.assertEqual(param.get_value('B', 2030), 4)
		self.assertEqual(param.get_value('A', 2030), 0)

	def test_values_outside_the_sets_and_duplicates(self):
		param = self.check_same_as_merge('REGION,YEAR,P\nC,2020,9\nA,2040,8\nA,2020,1\nA,2020,5\nA,2020,1\n')
		self.assertEqual(param.get_value('A', 2020), 1)  # first row of an index wins
		self.assertEqual(param.get_value('C', 2020), 0)


if __name__ == '__main__':
	unittest.main()
