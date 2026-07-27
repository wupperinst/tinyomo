#!/usr/bin/env python3
# -*- coding: utf-8 -*-
'''
This file defines classes replacing the Set, Param, Var, Constraint, and Objective Pyomo objects and necessary methods
to use them to build an LP problem.
The tinyomo ("tiny pyomo") module uses much less memory compared to Pyomo, which is critical with large problems.

@author: mathieusa
'''

__all__ = ('Sets', 'Set', 'Params', 'Param', 'Vars', 'Var', 'Constraints', 'Constraint', 'Objective', 'NonNegativeReals', 'Reals')

import os, math
from time import time
import polars as pl
import numpy as np
from functools import reduce

###############################################################################

# Private functions doing the heavy lifting

def _prepare_df_structure(set_structure, exchange=False):
	'''
	Take in a list of set names and a dictionary of set dataframes to build a
	dataframe correctly indexed (with all possible index combinations) for a
	given parameter. The VALUE colummn of the parameter dataframe is not provided,
	it will be dealt with in the get_Parameter functions().

	Parameters
	----------
	set_structure :     tuple
						Tuple of Set objects that should index the
						parameter for which a dataframe is to be prepared. These
						set names will be the dataframe's column names.
	exchange:           bool
						Should be True if the parameter for which a dataframe is
						to be prepared is one of the "exchange parameters" that
						is indexed by the set REGION twice (i.e. has two columns
						named REGION).
						False by default.
	Returns
	-------
	df :        polars DataFrame
				Correctly indexed parameter dataframe, only missing the VALUE column.
	'''
	param_set_index = [s.name for s in set_structure]
	sets = {s.name:s.data for s in set_structure}

	# For some Exchange parameters, two columns have the same name. They need
	# to be renamed to avoid problems.
	if exchange and (param_set_index[0]!='LOCATION_1' or param_set_index[1]!='LOCATION_2'):
		regions_to_from = ['LOCATION_1', 'LOCATION_2']
		regions_to_from.extend(param_set_index[2:])
		param_set_index = regions_to_from
		sets['LOCATION_1'] = sets['LOCATION']
		sets['LOCATION_2'] = sets['LOCATION']

	# For multiregional modelling, interregional cost parameters have two columns with the same name.
	if len(param_set_index)>=2 and (param_set_index[0]=='REGION') and (param_set_index[1]=='REGION'):
		regions_to_from = ['REGION_1', 'REGION_2']
		regions_to_from.extend(param_set_index[2:])
		param_set_index = regions_to_from
		sets['REGION_1'] = sets['REGION']
		sets['REGION_2'] = sets['REGION']

	# For some Retrofit parameters, two columns have the same name. They need
	# to be renamed to avoid problems.
	if len(param_set_index)>=2 and (param_set_index[0]=='TECHNOLOGY') and (param_set_index[1]=='TECHNOLOGY'):
		tech_current_retrofit = ['TECHNOLOGY_1', 'TECHNOLOGY_2']
		param_set_index = tech_current_retrofit
		sets['TECHNOLOGY_1'] = sets['TECHNOLOGY']
		sets['TECHNOLOGY_2'] = sets['TECHNOLOGY']

	# For some Impurity parameters, two columns have the same name. They need
	# to be renamed to avoid problems.
	if len(param_set_index)>=2 and (param_set_index[0]=='PRODUCT') and (param_set_index[1]=='PRODUCT'):
		tech_current_retrofit = ['PRODUCT_1', 'PRODUCT_2']
		param_set_index = tech_current_retrofit
		sets['PRODUCT_1'] = sets['PRODUCT']
		sets['PRODUCT_2'] = sets['PRODUCT']

	if len(param_set_index) == 1:
		df_param = sets[param_set_index[0]].rename({'VALUE': param_set_index[0]})
	else:
		# First set-index in first column (usually 'REGION')
		set_name = param_set_index[0]
		repeat_length = reduce(lambda x, y: x*y, [len(sets[s]) for s in param_set_index[1:]])
		col_dict = {
			set_name: np.repeat(sets[set_name]['VALUE'].to_numpy(), repeat_length)
		}

		# Second to second-to-last indices
		for set_name in param_set_index[1:-1]:
			set_pos = param_set_index.index(set_name)
			repeat_length = reduce(lambda x, y: x*y, [len(sets[s]) for s in param_set_index[set_pos+1:]])
			tile_length = reduce(lambda x, y: x*y, [len(sets[s]) for s in param_set_index[0:set_pos]])
			col_dict[set_name] = np.tile(np.repeat(sets[set_name]['VALUE'].to_numpy(), repeat_length), tile_length)

		# Last index
		set_name = param_set_index[-1]
		tile_length = reduce(lambda x, y: x*y, [len(sets[s]) for s in param_set_index[:-1]])
		col_dict[set_name] = np.tile(sets[set_name]['VALUE'].to_numpy(), tile_length)

		df_param = pl.DataFrame(col_dict)

	return df_param

###############################################################################

# OSeMOSYS Sets

class Sets(object):
	'''
	Class containing info on all Set objects.

	Constructor arguments:
		InputPath: string
			Path to folder containing the csv input files for the Sets.

	Public class attributes:
		input_path: string
			Path to folder containing the csv input files for the Sets.
		all: list
			Names of Set instantiated in the model.
		all_sets: list
			All Set objects instantiated in the model.
	 '''
	def __init__(self, InputPath=None):

		try:
			if InputPath==None:
				raise SyntaxError
		except SyntaxError:
				print('Cannot create a Set without a path to input data.')

		self.input_path = InputPath
		self.all = []
		self.all_sets = {}

class Set(object):
	'''
	Class replacing Pyomo's Set class.

	Constructor arguments:
		SetName: string
			Name of the Set, which should also be the name of the csv file containing the data.
		SetsGroup: Sets object
			Instance of the Sets class.

	Public class attributes:
		type: string
			Registers that the object is a Set.
		name: string
			The name of the Set.
		data: polars DataFrame
			Data from the input csv file.

	Public class method:
		get_index(self, val)
			Returns the index integer of the set for the value passed as argument.
	'''
	def __init__(self, SetName='', SetsGroup=None):

		# Verify that we got all we need to try and build a Set.
		try:
			if SetName=='' or not isinstance(SetName, str):
				raise NameError
		except NameError:
				print('Cannot create a Set without a proper name (non-empty string).')

		# Update and get info from SetsGroup object
		if not SetsGroup == None:
			SetsGroup.all.append(SetName)
			InputPath = SetsGroup.input_path

		# Try to build a Set's dataframe
		self.type = 'Set'
		self.name = SetName

		# For LOCATION_1 and LOCATION_2 get the set values from LOCATION
		if self.name=='LOCATION_1' or self.name=='LOCATION_2':
			SetName = 'LOCATION'
		# For REGION_1 and REGION_2 get the set values from REGION
		if self.name=='REGION_1' or self.name=='REGION_2':
			SetName = 'REGION'
		# For TECHNOLOGY_1 and TECHNOLOGY_2 get the set values from TECHNOLOGY
		if self.name=='TECHNOLOGY_1' or self.name=='TECHNOLOGY_2':
			SetName = 'TECHNOLOGY'
		# For PRODUCT_1 and PRODUCT_2 get the set values from PRODUCT
		if self.name=='PRODUCT_1' or self.name=='PRODUCT_2':
			SetName = 'PRODUCT'

		try:
			self.data = pl.read_csv(os.path.join(InputPath, SetName + '.csv')).unique(keep='first')
			# Make sure that the last column (with the data) is 'VALUE'
			last_col = self.data.columns[-1]
			if last_col != 'VALUE':
				self.data = self.data.rename({last_col: 'VALUE'})

			# Save the dataframe as dict for faster lookups in get_set_index() method of Constraint Class
			self.datadict = {i: row for i, row in enumerate(self.data.iter_rows(named=True))}
			# Update SetsGroup
			SetsGroup.all_sets[self.name] = self

			# Length of set (to avoid calculating it for each constraint)
			self.len = len(self.data)

			# Save the position of each set item in the set dataframe in a dict.
			val_series = self.data['VALUE'].to_list()
			self.pos = {val: idx for idx, val in enumerate(val_series)}

		except Exception as e:
			print('Could not get the data to create Set ' + SetName + '.')


	# Methods
	def get_index(self, val):
		'''
		Returns the index integer of the set for the value passed as argument.

		Arguments:
			val: int/str
		'''
		return self.pos[val]

###############################################################################

# OSeMOSYS Parameters

class Params(object):
	'''
	Class containing info on all Param objects.

	Constructor arguments:
		InputPath: string
			Path to folder containing the csv input files for the Params.

	Public class attributes:
		input_path: string
			Path to folder containing the csv input files for the Sets.
		all: list
			Names of Param instantiated in the model.
	 '''
	def __init__(self, InputPath=None, SetsGroup=None):

		try:
			if InputPath==None:
				raise SyntaxError
		except SyntaxError:
				print('Cannot create a Param without a path to input data.')

		self.input_path = InputPath
		self.all = []
		self.sets_group = SetsGroup

class Param(object):
	'''
	Class replacing Pyomo's Param class.

	Constructor arguments:
		*arg: Set objects
			Arbitrary number of Set object instances defining the index of the parameter.
		default: float
			Value to be used if no input data is provided.
		exchange: boolean
			True if building an Exchange parameter, i.e. a parameter that have
			two columns with the same name ('REGION').
		ParamName: string
			Name of the Param, which should also be the name of the csv file containing the data.
		ParamsGroup: Params object
			Instance of the Params class.

	Public class attributes:
		type: string
			Registers that the object is a Param.
		name: string
			The name of the Param.
		sets: list
			The sets indexing the parameter.
		data: dict
			Data converted to dictionary lookup.

	Public class method:
		get_value(self, *arg)
			Returns the value in the 'VALUE' column for the row defined by the
			values in all the other columns given in *arg.
	'''
	def __init__(self, *arg, default=0, exchange=False, ParamName='', ParamsGroup=None):

		# Verify that we got all we need to try and build a Param.
		try:
			if ParamName=='' or not isinstance(ParamName, str):
				raise NameError
		except NameError:
				print('Cannot create a Param without a proper name (non-empty string).')

		# Update and get info from ParamsGroup object
		if not ParamsGroup == None:
			ParamsGroup.all.append(ParamName)
			InputPath = ParamsGroup.input_path

		# Update Param's attributes
		self.type = 'Param'
		self.name = ParamName
		self.default = default
		self.sets = [a for a in arg]
		if exchange:
			self.sets[0] = ParamsGroup.sets_group.all_sets['LOCATION_1']
			self.sets[1] = ParamsGroup.sets_group.all_sets['LOCATION_2']
		self.set_len = {s.name:len(s.data) for s in self.sets}

		df_structure = _prepare_df_structure(arg, exchange=exchange)
		try:
			param_df = pl.read_csv(os.path.join(InputPath, ParamName + '.csv')).unique(keep='first')
			
			cols = param_df.columns
			rename_map = {}
			if exchange:
				rename_map[cols[0]] = 'LOCATION_1'
				rename_map[cols[1]] = 'LOCATION_2'
			if len(cols) > 1 and cols[1] == 'REGION.1':
				rename_map[cols[0]] = 'REGION_1'
				rename_map[cols[1]] = 'REGION_2'
			if len(cols) > 1 and cols[1] == 'TECHNOLOGY.1':
				rename_map[cols[0]] = 'TECHNOLOGY_1'
				rename_map[cols[1]] = 'TECHNOLOGY_2'
			if len(cols) > 1 and cols[1] == 'PRODUCT.1':
				rename_map[cols[0]] = 'PRODUCT_1'
				rename_map[cols[1]] = 'PRODUCT_2'

			if rename_map:
				param_df = param_df.rename(rename_map)

			# Merge with full structure
			join_cols = [c for c in df_structure.columns]
			merged_df = df_structure.join(param_df, on=join_cols, how='inner').drop_nulls()

			last_col = merged_df.columns[-1]
			if last_col != 'VALUE':
				merged_df = merged_df.rename({last_col: 'VALUE'})

			merged_df = merged_df.unique(subset=join_cols, keep='first')

			# Reshape to dict for fast O(1) lookups
			self.data = {}
			if len(join_cols) == 1:
				for row in merged_df.iter_rows(named=True):
					self.data[row[join_cols[0]]] = {'VALUE': row['VALUE']}
			else:
				for row in merged_df.iter_rows(named=True):
					key = tuple(row[c] for c in join_cols)
					self.data[key] = {'VALUE': row['VALUE']}

		except Exception as e:
			print('Could not get correct input data to create Param ' + ParamName + '.'
				  + ' Using default values.')
			self.data = {}

	# Methods
	def get_value(self, *arg):
		'''
		Returns the value in the 'VALUE' column for the row defined by the
		values in all the other columns given in *arg.

		Arguments:
			*arg: Set objects
				Arbitrary number of Set object instances defining the index of the parameter.
		'''
		if len(arg)==1:
			try:
				return self.data[arg[0]]['VALUE']
			except KeyError:
				return self.default
		else:
			try:
				return self.data[arg]['VALUE']
			except KeyError:
				return self.default


###############################################################################

# OSeMOSYS Variables

class NonNegativeReals(object):
	'''
	Class defining bounds for variables in the domian [0, +inf[
	'''
	def __init__(self):
		self.lower = "0"
		self.upper = "+inf"


class Reals(object):
	'''
	Class defining bounds for variables in the domian [-inf, +inf[
	'''
	def __init__(self):
		self.lower = "-inf"
		self.upper = "+inf"


class Vars(object):
	'''
	Class containing info on all Var objects.
	'''
	def __init__(self, OutputPath=None, SetsGroup=None):

		try:
			if OutputPath==None:
				raise SyntaxError
		except SyntaxError:
				print('Cannot save modelling results without a path to output data.')

		self.output_path = OutputPath
		self.all = []
		self.all_vars = []
		self.relevant_vars = set()
		self.sets_group = SetsGroup

class Var(object):
	'''
	Class replacing Pyomo's Var class.
	'''
	def __init__(self, *arg, domain=None, initialize=0.0, exchange=False, VarName='', VarsGroup=None):

		try:
			if VarName=='' or not isinstance(VarName, str):
				raise NameError
		except NameError:
				print('Cannot create a Var without a proper name (non-empty string).')

		self.type = 'Var'
		self.name = VarName
		self.sets = [a for a in arg]
		if exchange:
			self.sets[0] = VarsGroup.sets_group.all_sets['LOCATION_1']
			self.sets[1] = VarsGroup.sets_group.all_sets['LOCATION_2']
		self.set_len = {s.name:len(s.data) for s in self.sets}
		self.exchange = exchange
		
		domain = domain()
		self.lower = domain.lower
		self.upper = domain.upper

		if not VarsGroup == None:
			if VarsGroup.all_vars == []:
				prev_max_index = 0
				len_var_index = reduce(lambda x, y: x*y, [len(a.data) for a in arg])
				self.positions = {'pos': 1,
								  'index_start': prev_max_index + 1,
								  'index_end': prev_max_index + len_var_index}
			else:
				prev_max_index = max([var.positions['index_end'] for var in VarsGroup.all_vars])
				if arg:
					len_var_index = reduce(lambda x, y: x*y, [len(a.data) for a in arg])
					self.positions = {'pos': len(VarsGroup.all) + 1,
								  	'index_start': prev_max_index + 1,
								  	'index_end': prev_max_index + len_var_index}
				else:
					len_var_index = 0
					self.positions = {'pos': len(VarsGroup.all) + 1,
									  'index_start': prev_max_index + 1,
									  'index_end': prev_max_index + len_var_index}

			VarsGroup.all.append(VarName)
			VarsGroup.all_vars.append(self)

	# Methods
	def get_index_label(self, *arg):
		set_len = self.set_len
		set_pos = {self.sets[i].name:self.sets[i].pos[arg[i]] for i in range(0, len(arg))}

		index_label = 0
		if len(self.sets) == 1:
			index_label = set_pos[self.sets[0].name]
		else:
			for i in range(0, len(self.sets)-1):
				index_label += set_pos[self.sets[i].name] * reduce(lambda x, y: x*y, [set_len[s.name] for s in self.sets[i+1:]])
			index_label += set_pos[self.sets[len(self.sets)-1].name]

		return index_label + self.positions['index_start']

###############################################################################

# OSeMOSYS Constraints

class Constraints(object):
	def __init__(self, OutputPath=None, SetsGroup=None):

		try:
			if OutputPath==None:
				raise SyntaxError
		except SyntaxError:
				print('Cannot save modelling results without a path to output data.')

		self.output_path = OutputPath
		self.all = []
		self.all_cons = []
		self.sets_group = SetsGroup

class Constraint(object):
	def __init__(self, *arg, rule=None, ConsName='', ConsGroup=None, exchange=False):

		try:
			if ConsName=='' or not isinstance(ConsName, str):
				raise NameError
		except NameError:
				self.name = rule.__name__[:-5]

		self.type = 'Constraint'
		self.name = ConsName
		self.sets = [a for a in arg]
		if exchange:
			self.sets[0] = ConsGroup.sets_group.all_sets['LOCATION_1']
			self.sets[1] = ConsGroup.sets_group.all_sets['LOCATION_2']
		self.rule = rule
		self.stacked_index = [reduce(lambda x, y: x*y, [len(s.data) for s in self.sets[set_pos+1:]]) for set_pos in range(0, len(self.sets)-1)]
		
		if not ConsGroup == None:
			if ConsGroup.all_cons == []:
				prev_max_index = 0
				len_var_index = reduce(lambda x, y: x*y, [len(a.data) for a in arg])
				self.positions = {'pos': 1,
								  'index_start': prev_max_index + 1,
								  'index_end': prev_max_index + len_var_index}
			else:
				prev_max_index = max([cons.positions['index_end'] for cons in ConsGroup.all_cons])
				if arg:
					len_var_index = reduce(lambda x, y: x*y, [len(a.data) for a in arg])
					self.positions = {'pos': len(ConsGroup.all) + 1,
								  	'index_start': prev_max_index + 1,
								  	'index_end': prev_max_index + len_var_index}
				else:
					len_var_index = 0
					self.positions = {'pos': len(ConsGroup.all) + 1,
									  'index_start': prev_max_index + 1,
									  'index_end': prev_max_index + len_var_index}

			ConsGroup.all.append(ConsName)
			ConsGroup.all_cons.append(self)

	def get_set_index(self):
		len_sets = [s.len for s in self.sets]
		nb_sets = len(len_sets)
		cum_len_sets = [math.prod(len_sets[i:]) for i in range(0,len(len_sets))]

		index_label = 0
		index_label_end = self.positions['index_end'] - self.positions['index_start']
		while index_label <= index_label_end:
			set_index = [(index_label//cum_len_sets[i+1])%len_sets[i]
				if i<nb_sets-1 else index_label%len_sets[i]
				for i in range(0,nb_sets)]
			set_index_labels = [self.sets[i].datadict[set_index[i]]['VALUE'] for i in range(0,nb_sets)]
			yield(set_index_labels)
			index_label += 1

###############################################################################

# OSeMOSYS Objective

class Objective(object):
	def __init__(self, rule=None, ObjName=''):

		try:
			if ObjName=='' or not isinstance(ObjName, str):
				raise NameError
		except NameError:
				print('Cannot create an Objective without a proper name (non-empty string).')

		self.type = 'Objective'
		self.name = ObjName
		self.rule = rule

###############################################################################

# LP problem

def write_objective(Obj, output_path):
	print('Writing objective of the LP problem...')
	objective_filename = os.path.join(output_path, "objective_polar.txt")
	objective_file = open(objective_filename,"w")
	objective_file.write("\\* ITOM_tinyomo *\\")
	objective_file.write("\n\n")
	objective_file.write("min\nOBJ:\n")

	obj_data = Obj.rule()

	for pair in obj_data:
		coeff = pair[0]
		var_index = pair[1]
		if isinstance(var_index, list):
			if isinstance (coeff, list):
				for i in range(0,len(coeff)):
					objective_file.write("{}{} x{}\n".format("+" if coeff[i] >= 0 else "", coeff[i], var_index[i]))
			else:
				for single_var_index in var_index:
					objective_file.write("{}{} x{}\n".format("+" if coeff >= 0 else "", coeff, single_var_index))
		else:
			objective_file.write("{}{} x{}\n".format("+" if coeff >= 0 else "", coeff, var_index))
	objective_file.close()

	return None

def write_constraints(ConsGroup, VarsGroup, SingleCons=None, shadow=False):
	print('Writing constraints of the LP problem...')
	constraints_filename = os.path.join(ConsGroup.output_path, "constraints_polar.txt")
	constraints_file = open(constraints_filename,"w")
	constraints_file.write("\ns.t.\n\n")

	if shadow:
		shadow_filename = os.path.join(ConsGroup.output_path, "constraints_detailed_polar.txt")
		shadow_file = open(shadow_filename,"w")
		shadow_file.write("c.tinyomo,c.name,index\n")

	if not SingleCons is None:
		constraints = [SingleCons]
	else:
		constraints = ConsGroup.all_cons

	for c in constraints:

		tc0 = time()
		set_index_gen = c.get_set_index()
		for position in range(c.positions['index_start'], c.positions['index_end']+1):

			set_index = next(set_index_gen)
			cons_data = c.rule(*set_index)

			if not cons_data is None:

				constraints_file.write("c_{}_c{}_:\n".format("e" if cons_data['sense'] == "==" else ("u" if cons_data['sense'] == "<=" else "l"), position))

				if shadow:
					shadow_file.write("c_{}_c{}_,{},{}\n".format("e" if cons_data['sense'] == "==" else ("u" if cons_data['sense'] == "<=" else "l"),
										position, c.name, ';'.join([str(s) for s in set_index])))


				for pair in cons_data['lhs']:
					coeff = pair[0]
					var_index = pair[1]
					if isinstance(var_index, list):
						VarsGroup.relevant_vars.update(var_index)
						if isinstance (coeff, list):
							for i in range(0,len(coeff)):
								constraints_file.write("{}{} x{}\n".format("+" if coeff[i] >= 0 else "", coeff[i], var_index[i]))
						else:
							for single_var_index in var_index:
								constraints_file.write("{}{} x{}\n".format("+" if coeff >= 0 else "", coeff, single_var_index))
					else:
						VarsGroup.relevant_vars.add(var_index)
						constraints_file.write("{}{} x{}\n".format("+" if coeff >= 0 else "", coeff, var_index))

				constraints_file.write("{} {}\n\n".format("=" if cons_data['sense'] == "==" else cons_data['sense'], cons_data['rhs']))
		tc1 = time()
		print('     ' + c.name + ': ' + str(int(tc1-tc0)) + ' s')

	constraints_file.close()
	if shadow:
		shadow_file.close()

	return None

def write_bounds(VarsGroup):
	print('Writing variable bounds of the LP problem...')
	bounds_filename = os.path.join(VarsGroup.output_path, "bounds.txt")
	bounds_file = open(bounds_filename,"w")
	bounds_file.write("c_e_ONE_VAR_CONSTANT: \nONE_VAR_CONSTANT = 1.0\n\nbounds\n")

	for v in VarsGroup.all_vars:
		lower = v.lower
		upper = v.upper
		positions = range(v.positions['index_start'], v.positions['index_end']+1)
		relevant_positions = VarsGroup.relevant_vars.intersection(positions)
		for position in relevant_positions:
			bounds_file.write("   {} <= x{} <= {}\n".format(lower, position, upper))

		print('     ' + v.name)

	bounds_file.write("end\n")
	bounds_file.close()

	return None

def write_lp(output_path, keep_files=False):
	objective_filename = os.path.join(output_path, "objective_polar.txt")
	constraints_filename = os.path.join(output_path, "constraints_polar.txt")
	bounds_filename = os.path.join(output_path, "bounds_polar.txt")
	lp_filename = os.path.join(output_path, "problem_polar.lp")

	os.system("cat {} {} {} > {}".format(objective_filename, constraints_filename, bounds_filename, lp_filename))
	if not keep_files:
	   for filename in [objective_filename, constraints_filename, bounds_filename]:
		   os.system("rm "+ filename)

	return None

def write_parameters(*arg, output_path=None):
	print('Writing parameters of the LP problem...')
	for p in arg:
		if isinstance(p.data, dict):
			# If stored as dictionary, extract key/value rows to export via Polars
			rows = []
			for k, v in p.data.items():
				if isinstance(k, tuple):
					row = list(k) + [v['VALUE']]
				else:
					row = [k, v['VALUE']]
				rows.append(row)
			
			col_names = [s.name for s in p.sets] + ['VALUE']
			df_out = pl.DataFrame(rows, schema=col_names, orient="row")
			df_out.write_csv(os.path.join(output_path, p.name + ".csv"))
		else:
			p.data.write_csv(os.path.join(output_path, p.name + ".csv"))

	return None

def write_constraints_overview(ConsGroup):
    print('Writing index information for constraints of the LP problem...')
    cons_filename = os.path.join(ConsGroup.output_path, "constraints_overview.txt")
    cons_file = open(cons_filename,"w")
    cons_file.write("cons_name,position,index_start,index_end,index_sets,\n")

    for c in ConsGroup.all_cons:
        cons_file.write("{},{},{},{},{}\n".format(c.name, c.positions['pos'], c.positions['index_start'], c.positions['index_end'], ';'.join([i.name for i in c.sets])))
    cons_file.close()

    return None

def write_variables_overview(VarsGroup):
    print('Writing index information for variables of the LP problem...')
    vars_filename = os.path.join(VarsGroup.output_path, "variables_overview.txt")
    vars_file = open(vars_filename,"w")
    vars_file.write("var_name,index_length,index_sets,\n")

    for v in VarsGroup.all_vars:
        vars_file.write("{},{},{}\n".format(v.name, str(len(v.sets)), ';'.join([i.name for i in v.sets])))
    vars_file.close()

    return None

def write_variables(VarsGroup):
	print('Writing variables of the LP problem...')
	vars_filename = os.path.join(VarsGroup.output_path, "variables.txt")
	vars_file = open(vars_filename,"w")
	vars_file.write("x_index,x,var_name,var_index,var_lp\n")

	for v in VarsGroup.all_vars:
		len_sets = [s.len for s in v.sets]
		nb_sets = len(len_sets)
		cum_len_sets = [math.prod(len_sets[i:]) for i in range(0,len(len_sets))]

		positions = range(v.positions['index_start'], v.positions['index_end']+1)
		relevant_positions = VarsGroup.relevant_vars.intersection(positions)
		for position in relevant_positions:
			index_label = position - v.positions['index_start']
			set_index = [(index_label//cum_len_sets[i+1])%len_sets[i]
							if i<nb_sets-1 else index_label%len_sets[i]
							for i in range(0,nb_sets)]
			set_index_labels = [str(v.sets[i].datadict[set_index[i]]['VALUE']) for i in range(0,nb_sets)]
			var_name_pyomo = '_'.join('_'.join(set_index_labels).split('-'))
			var_name_pyomo = '_'.join(var_name_pyomo.split(' '))
			vars_file.write("{},x{},{},{},{}({})\n".format(position, position, v.name, ';'.join(set_index_labels), v.name, var_name_pyomo))
	vars_file.close()
	return None

###########################################################################
# LIKE PYOMO
###########################################################################

def write_objective_likepyomo(Obj, output_path):
	df_vars = pl.read_csv(os.path.join(output_path, "variables.txt"))
	df_vars = df_vars.with_columns(pl.col('x_index').cast(pl.Int32))

	# Construct dictionary for instant lookups
	var_map = dict(zip(df_vars['x_index'].to_list(), df_vars['var_lp'].to_list()))

	print('[LIKE-PYOMO] Writing objective of the LP problem...')
	objective_filename = os.path.join(output_path, "objective_likepyomo.txt")
	objective_file = open(objective_filename,"w")
	objective_file.write("\\* ITOM_tinyomo *\\")
	objective_file.write("\n\n")
	objective_file.write("min\nOBJ:\n")

	obj_data = Obj.rule()

	for pair in obj_data:
		coeff = pair[0]
		var_index = pair[1]
		if isinstance(var_index, list):
			if isinstance (coeff, list):
				for i in range(0,len(coeff)):
					objective_file.write("{}{} {}\n".format("+" if coeff[i] >= 0 else "", coeff[i], var_map[var_index[i]]))
			else:
				for single_var_index in var_index:
					objective_file.write("{}{} {}\n".format("+" if coeff >= 0 else "", coeff, var_map[single_var_index]))
		else:
			objective_file.write("{}{} {}\n".format("+" if coeff >= 0 else "", coeff, var_map[var_index]))
	objective_file.close()

	return None

def write_constraints_likepyomo(ConsGroup, VarsGroup, SingleCons=None):
	df_vars = pl.read_csv(os.path.join(ConsGroup.output_path, "variables.txt"))
	df_vars = df_vars.with_columns(pl.col('x_index').cast(pl.Int32))
	var_map = dict(zip(df_vars['x_index'].to_list(), df_vars['var_lp'].to_list()))

	print('[LIKE-PYOMO] Writing constraints of the LP problem...')
	constraints_filename = os.path.join(ConsGroup.output_path, "constraints_likepyomo.txt")
	constraints_file = open(constraints_filename,"w")
	constraints_file.write("\ns.t.\n\n")

	if not SingleCons is None:
		constraints = [SingleCons]
	else:
		constraints = ConsGroup.all_cons

	for c in constraints:

		tc0 = time()
		set_index_gen = c.get_set_index()
		for position in range(c.positions['index_start'], c.positions['index_end']+1):

			set_index = next(set_index_gen)
			cons_data = c.rule(*set_index)

			if not cons_data is None:
				index_pyomo = '_'.join('_'.join([str(i) for i in set_index]).split('-'))
				index_pyomo = '_'.join(index_pyomo.split(' '))
				constraints_file.write("c_{}_{}({})_:\n".format("e" if cons_data['sense'] == "==" else ("u" if cons_data['sense'] == "<=" else "l"), c.name, index_pyomo))

				for pair in cons_data['lhs']:
					coeff = pair[0]
					var_index = pair[1]
					if isinstance(var_index, list):
						VarsGroup.relevant_vars.update(var_index)
						if isinstance (coeff, list):
							for i in range(0,len(coeff)):
								constraints_file.write("{}{} {}\n".format("+" if coeff[i] >= 0 else "", coeff[i], var_map[var_index[i]]))
						else:
							for single_var_index in var_index:
								constraints_file.write("{}{} {}\n".format("+" if coeff >= 0 else "", coeff, var_map[single_var_index]))
					else:
						VarsGroup.relevant_vars.add(var_index)
						constraints_file.write("{}{} {}\n".format("+" if coeff >= 0 else "", coeff, var_map[var_index]))

				constraints_file.write("{} {}\n\n".format("=" if cons_data['sense'] == "==" else cons_data['sense'], cons_data['rhs']))
		tc1 = time()
		print('     ' + c.name + ': ' + str(int(tc1-tc0)) + ' s')

	constraints_file.close()

	return None

def write_bounds_likepyomo(VarsGroup):
	df_vars = pl.read_csv(os.path.join(VarsGroup.output_path, "variables.txt"))
	df_vars = df_vars.with_columns(pl.col('x_index').cast(pl.Int32))
	var_map = dict(zip(df_vars['x_index'].to_list(), df_vars['var_lp'].to_list()))

	print('[LIKE-PYOMO] Writing variable bounds of the LP problem...')
	bounds_filename = os.path.join(VarsGroup.output_path, "bounds_likepyomo.txt")
	bounds_file = open(bounds_filename,"w")
	bounds_file.write("c_e_ONE_VAR_CONSTANT: \nONE_VAR_CONSTANT = 1.0\n\nbounds\n")

	for v in VarsGroup.all_vars:
		lower = v.lower
		upper = v.upper

		positions = range(v.positions['index_start'], v.positions['index_end']+1)
		relevant_positions = VarsGroup.relevant_vars.intersection(positions)
		for position in relevant_positions:
			bounds_file.write("   {} <= {} <= {}\n".format(lower, var_map[position], upper))

		print('     ' + v.name)

	bounds_file.write("end\n")
	bounds_file.close()

	return None

def write_lp_likepyomo(output_path, keep_files=False):
	objective_filename = os.path.join(output_path, "objective_likepyomo.txt")
	constraints_filename = os.path.join(output_path, "constraints_likepyomo.txt")
	bounds_filename = os.path.join(output_path, "bounds_likepyomo.txt")
	lp_filename = os.path.join(output_path, "problem_likepyomo.lp")

	os.system("cat {} {} {} > {}".format(objective_filename, constraints_filename, bounds_filename, lp_filename))
	if not keep_files:
	   for filename in [objective_filename, constraints_filename, bounds_filename]:
		   os.system("rm "+ filename)

	return None