

def parse_cls_name_with_flags(input_str: str):
    # I know...
    cls_ref = input_str.split("_")[0]
    flags = {}
    for i in range(1, len(input_str.split("_"))):
        flags[input_str.split("_")[i]] = True
    return cls_ref, flags
