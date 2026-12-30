import copy
import numpy as np

def expression_interpreter(expr, variables):
    allowed_for_var=("+","-","*","/",")","(",",")
    for var in variables.keys():
        value = variables[var]
        last_find=0
        while expr.find(var,last_find)!=-1:
            isVar=True
            b=expr.find(var,last_find)-1
            e=b+len(var)+1
            expr_len=len(expr)
            for j in [b,e]:
                if j!=-1 and j!=expr_len:
                    ch=expr[j]
                    if not(ch in allowed_for_var):
                        isVar=False
                        #print(expr[j])
            if e!=expr_len:
                if expr[e]=="(":
                    isVar = False

            #print(expr,var,expr.find(var,last_find),isVar,e)
            if isVar:
                expr=expr[:b+1]+str(value)+expr[e:]
                #expr=expr.replace(var,str(value),1)
            else:
                last_find=e
    return expr

def compute_function_in_expression(expr, functions):
    for name in functions.keys():
        func = functions[name]
        while expr.find(name+"(")!=-1:
            b = expr.find(name+"(")
            br_1 = expr.find("(",b)
            br_2 = expr.find(")", b)
            args=[float(arg) for arg in expr[br_1+1:br_2].split(",")]
            expr = expr.replace(expr[b:br_2+1], str(func(*args)), 1)
    return expr



def compute_expressions(expressions,variables={},functions={}):
    vars = copy.deepcopy(variables)
    expression_values=copy.deepcopy(expressions)
    for expr_name in expressions.keys():
        expr = expression_interpreter(expressions[expr_name],vars)
        expr = compute_function_in_expression(expr, functions)
        expression_values[expr_name]=eval("lambda: "+expr)()
        vars[expr_name]=expression_values[expr_name]
    return expression_values



if __name__=="__main__":
    variables={"g":1.4,"mu_bulk":0,"lambda":0.1,"ro0":1.2,"u0":1,"v0":2,"p0":3,"T0":4,"t":7,"dt":8}

    functions={"ro_b": lambda i: [1,2][int(i)],
               "u_b": lambda i: [-4,4][int(i)],
               "v_b": lambda i: [4,6][int(i)],
               "p_b": lambda i: [5,7][int(i)],
               "T_b": lambda i: [3,4][int(i)],
               "mu": eval("lambda T:"+ "0.01+T")}
    expressions={"a":"g*u0/u_b(0)",
                 "b":"mu(T0)",
                 "c":"a+b"}
    expression_values=compute_expressions(expressions,variables,functions)
    print(expression_values)