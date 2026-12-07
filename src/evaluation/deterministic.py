"""Conservative verifier suggestions; no generated explanation is self-certified."""
from fractions import Fraction
import ast,json,re,time

def suggest(case,content,cfg):
    spec=case.get('verifier');start=time.perf_counter();result={'proposed_correct':None,'explanation_verified':False,'method':'semantic review required'}
    if not spec:return result
    matches=re.findall(r'<response>([\s\S]*?)</response>',content);answer=matches[0].strip() if len(matches)==1 else content.strip()
    try:
        kind=spec['type'];result['method']=kind
        if kind=='literal':result['proposed_correct']=answer==spec['expected']
        elif kind=='json_equal':result['proposed_correct']=json.loads(answer)==spec['expected']
        elif kind=='numeric':
            # Refuse ambiguous prose/multiple numerical claims rather than picking
            # a convenient last number or silently dropping units.
            match=re.fullmatch(r'\s*([-+]?\d+(?:\.\d+)?(?:/\d+)?)\s*([^\d]*)',answer)
            if match and match[2].strip().casefold()==spec.get('unit','').strip().casefold():result['proposed_correct']=abs(Fraction(match[1])-Fraction(str(spec['expected'])))<=Fraction(str(spec.get('absolute_tolerance',0)))
        elif kind=='python_syntax':ast.parse(answer);result['syntax_valid']=True
        elif kind=='python_tests':
            if not cfg['code_validation']['enabled']:result['method']='code execution disabled; semantic review required'
            else:
                blocks=re.findall(r'```(?:python)?\s*\n([\s\S]*?)```',answer)
                if len(blocks)==1:
                    from ..data.code_validation import validate_python
                    checks=validate_python(blocks[0],spec['tests'],cfg['code_validation']);result['test_evidence']=checks;result['proposed_correct']=checks['passed']
    except (ValueError,TypeError,KeyError,SyntaxError,ZeroDivisionError,json.JSONDecodeError) as exc:result['verifier_error']=str(exc)
    result['latency_s']=time.perf_counter()-start;return result
