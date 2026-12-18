import numpy as np

class ArrayTypeDescriptor(object):

    ENTRY_TYPE_INT = 0
    ENTRY_TYPE_FLOAT = 1
    ENTRY_TYPE_BOOL = 2
    ENTRY_TYPE_ONE_HOT = 3

    def __init__(self, descriptor: list):
        self.descriptor = descriptor

    def get_dim(self):
        return len(self.descriptor)

    def get_exclude_type_bitmask(self, exclude_types):
        return np.array([entry_desc not in exclude_types for entry_desc in self.descriptor])
