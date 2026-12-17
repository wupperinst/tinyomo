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

	def test_set_values(self):
		sets, region, year = self.sets()
		self.assertEqual(year.values, [2020, 2030])
		self.assertEqual(year.values, list(year.data.VALUE))
		self.assertIs(type(year.values[0]), int)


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


# LP files of build_small_model() written by tinyomo before the speed-ups (main, 79cae3a)
GOLDEN_CONSTRAINTS = '\ns.t.\n\nc_e_c1_:\n+1 x1\n+0 x5\n+0 x7\n+0 x9\n= 0\n\nc_e_c2_:\n+1 x2\n+0 x6\n-2.5 x8\n+0 x10\n= 0\n\nc_e_c3_:\n+1 x3\n-4.0 x11\n+1.0 x13\n+0 x15\n= 0\n\nc_e_c4_:\n+1 x4\n+0 x12\n+0 x14\n+0 x16\n= 0\n\nc_u_c7_:\n+-0.0 x7\n+2 x1\n<= 1.5\n\nc_u_c8_:\n+-0.0 x8\n+2 x2\n<= 1.5\n\nc_u_c13_:\n+-0.0 x13\n+2 x3\n<= 1.5\n\nc_u_c14_:\n+-0.0 x14\n+2 x4\n<= 1.5\n\n'
GOLDEN_BOUNDS = 'c_e_ONE_VAR_CONSTANT: \nONE_VAR_CONSTANT = 1.0\n\nbounds\n   0 <= x1 <= +inf\n   0 <= x2 <= +inf\n   0 <= x3 <= +inf\n   0 <= x4 <= +inf\n   -inf <= x5 <= +inf\n   -inf <= x6 <= +inf\n   -inf <= x7 <= +inf\n   -inf <= x8 <= +inf\n   -inf <= x9 <= +inf\n   -inf <= x10 <= +inf\n   -inf <= x11 <= +inf\n   -inf <= x12 <= +inf\n   -inf <= x13 <= +inf\n   -inf <= x14 <= +inf\n   -inf <= x15 <= +inf\n   -inf <= x16 <= +inf\nend\n'
GOLDEN_VARIABLES = 'x_index,x,var_name,var_index,var_lp\n1,x1,Total,A;2020,Total(A_2020)\n2,x2,Total,A;2030,Total(A_2030)\n3,x3,Total,B;2020,Total(B_2020)\n4,x4,Total,B;2030,Total(B_2030)\n5,x5,Activity,A;t1;2020,Activity(A_t1_2020)\n6,x6,Activity,A;t1;2030,Activity(A_t1_2030)\n7,x7,Activity,A;t-2;2020,Activity(A_t_2_2020)\n8,x8,Activity,A;t-2;2030,Activity(A_t_2_2030)\n9,x9,Activity,A;t 3;2020,Activity(A_t_3_2020)\n10,x10,Activity,A;t 3;2030,Activity(A_t_3_2030)\n11,x11,Activity,B;t1;2020,Activity(B_t1_2020)\n12,x12,Activity,B;t1;2030,Activity(B_t1_2030)\n13,x13,Activity,B;t-2;2020,Activity(B_t_2_2020)\n14,x14,Activity,B;t-2;2030,Activity(B_t_2_2030)\n15,x15,Activity,B;t 3;2020,Activity(B_t_3_2020)\n16,x16,Activity,B;t 3;2030,Activity(B_t_3_2030)\n'

def build_small_model(path, sparse):
	'''
	A small model with variables indexed by one and three sets, a parameter and two constraint blocks, one
	of which is almost empty (only technology t2). Writes constraints.txt, bounds.txt and variables.txt to
	path and returns their contents.
	'''
	write_csv(path, 'REGION', 'REGION\nA\nB\n')
	write_csv(path, 'YEAR', 'YEAR\n2020\n2030\n')
	write_csv(path, 'TECHNOLOGY', 'TECHNOLOGY\nt1\nt-2\nt 3\n')
	write_csv(path, 'Capacity', 'REGION,TECHNOLOGY,YEAR,Capacity\nA,t-2,2030,2.5\nB,t-2,2020,-1\nB,t1,2020,4\n')
	with redirect_stdout(StringIO()):
		sets = to.Sets(InputPath=path)
		region = to.Set(SetName='REGION', SetsGroup=sets)
		year = to.Set(SetName='YEAR', SetsGroup=sets)
		technology = to.Set(SetName='TECHNOLOGY', SetsGroup=sets)
		params = to.Params(InputPath=path, SetsGroup=sets)
		capacity = to.Param(region, technology, year, default=0, ParamName='Capacity', ParamsGroup=params)
		variables = to.Vars(OutputPath=path, SetsGroup=sets)
		total = to.Var(region, year, domain=to.NonNegativeReals, VarName='Total', VarsGroup=variables)
		activity = to.Var(region, technology, year, domain=to.Reals, VarName='Activity', VarsGroup=variables)
		constraints = to.Constraints(OutputPath=path, SetsGroup=sets)

		def total_rule(r, y):
			return {'lhs': [(1, total.get_index_label(r, y)),
							([-capacity.get_value(r, t, y) for t in technology.data.VALUE],
							 [activity.get_index_label(r, t, y) for t in technology.data.VALUE])],
					'rhs': 0, 'sense': '=='}

		def only_t2_rule(r, t, y):
			if t != 't-2':
				return None
			return {'lhs': [(-0.0, activity.get_index_label(r, t, y)), (2, total.get_index_label(r, y))],
					'rhs': 1.5, 'sense': '<='}

		def only_t2_positions():
			return [(ir, 1, iy) for ir in range(region.len) for iy in range(year.len)]

		to.Constraint(region, year, rule=total_rule, ConsName='Total', ConsGroup=constraints)
		extra = {'sparse': only_t2_positions} if sparse else {}
		to.Constraint(region, technology, year, rule=only_t2_rule, ConsName='OnlyT2', ConsGroup=constraints, **extra)
		to.write_constraints(constraints, variables)
		to.write_bounds(variables)
		to.write_variables(variables)
	contents = {}
	for name in ('constraints.txt', 'bounds.txt', 'variables.txt'):
		with open(os.path.join(path, name)) as f:
			contents[name] = f.read()
	return contents


class TestLPFiles(unittest.TestCase):

	def build(self, sparse):
		with tempfile.TemporaryDirectory() as path:
			return build_small_model(path, sparse)

	def test_sparse_gives_the_same_files_as_dense(self):
		self.assertEqual(self.build(sparse=True), self.build(sparse=False))

	def test_files_unchanged(self):
		# Output of the code before the speed-ups; the LP files must stay byte-identical.
		files = self.build(sparse=True)
		self.assertEqual(files['constraints.txt'], GOLDEN_CONSTRAINTS)
		self.assertEqual(files['bounds.txt'], GOLDEN_BOUNDS)
		self.assertEqual(files['variables.txt'], GOLDEN_VARIABLES)

	def test_sparse_positions_must_ascend(self):
		with tempfile.TemporaryDirectory() as path:
			write_csv(path, 'REGION', 'REGION\nA\nB\n')
			with redirect_stdout(StringIO()):
				sets = to.Sets(InputPath=path)
				region = to.Set(SetName='REGION', SetsGroup=sets)
				variables = to.Vars(OutputPath=path, SetsGroup=sets)
				x = to.Var(region, domain=to.Reals, VarName='X', VarsGroup=variables)
				constraints = to.Constraints(OutputPath=path, SetsGroup=sets)
				to.Constraint(region, rule=lambda r: {'lhs': [(1, x.get_index_label(r))], 'rhs': 0, 'sense': '>='},
							  ConsName='C', ConsGroup=constraints, sparse=lambda: [(1,), (0,)])
				with self.assertRaises(ValueError):
					to.write_constraints(constraints, variables)


class TestVarIndexLabel(InputFolder):

	def test_labels(self):
		sets, region, year = self.sets()
		variables = to.Vars(OutputPath=self.path, SetsGroup=sets)
		to.Var(region, domain=to.Reals, VarName='First', VarsGroup=variables)
		x = to.Var(region, year, region, domain=to.Reals, VarName='X', VarsGroup=variables)
		# First takes positions 1-2, X 3-10, with the last set varying fastest
		self.assertEqual(x.get_index_label('A', 2020, 'A'), 3)
		self.assertEqual(x.get_index_label('A', 2020, 'B'), 4)
		self.assertEqual(x.get_index_label('A', 2030, 'A'), 5)
		self.assertEqual(x.get_index_label('B', 2030, 'B'), 10)
		with self.assertRaises(TypeError):
			x.get_index_label('A', 2020)


if __name__ == '__main__':
	unittest.main()
