import os
import sys
sys.path.append("..")
import json
import time
from copy import deepcopy


def structurePrompt(input: str, generate_pydantic): 
    
    SYS_PROMPT_MAKER = (
        "You are an expert in extracting parameters for topology optimization. "
        "Return a JSON object with two fields: <physics> and <mesh>. "
        "<physics> must include at least 'E' and 'nu'. "
        "<mesh> must include 'nx', 'ny', 'nz', 'lx', 'ly', 'lz', "
        "and must embed the physics parameters as a nested object under 'physics'. "
        "All numeric values must be floats or ints (not strings)."
    )
     
    USER_PROMPT = f'Context: ```{input}``` \n\ Extract the structured JSON: '
    
    print ('Generating structure...')
    result  =  generate_pydantic(system_prompt=SYS_PROMPT_MAKER, prompt=USER_PROMPT)
    
    return result


def make_structure_from_text (txt, generate_pydantic):    

        result = structurePrompt(txt,generate_pydantic)

        return result 
