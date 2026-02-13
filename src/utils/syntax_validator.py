"""
Syntax validation using Python AST (Bonus Feature)
"""

import ast
import warnings


def is_valid_python_syntax(code):
    """
    Check if code is syntactically valid Python.
    
    Args:
        code: Python code string
    
    Returns:
        bool: True if valid, False otherwise
    """
    if not code or not code.strip():
        return False
    
    try:
        ast.parse(code)
        return True
    except (SyntaxError, ValueError):
        return False


def validate_generated_codes(predictions, references=None):
    """
    Validate syntax of generated code snippets.
    
    Args:
        predictions: List of generated code strings
        references: Optional list of reference code strings
    
    Returns:
        Dictionary with validation statistics
    """
    stats = {
        'total': len(predictions),
        'valid_predictions': 0,
        'invalid_predictions': 0,
        'syntax_accuracy': 0.0,
        'examples': {
            'valid': [],
            'invalid': []
        }
    }
    
    if references:
        stats['valid_references'] = 0
        stats['invalid_references'] = 0
    
    # Validate predictions
    for i, pred in enumerate(predictions):
        is_valid = is_valid_python_syntax(pred)
        
        if is_valid:
            stats['valid_predictions'] += 1
            if len(stats['examples']['valid']) < 3:
                stats['examples']['valid'].append({
                    'index': i,
                    'code': pred
                })
        else:
            stats['invalid_predictions'] += 1
            if len(stats['examples']['invalid']) < 3:
                stats['examples']['invalid'].append({
                    'index': i,
                    'code': pred
                })
    
    # Validate references if provided
    if references:
        for ref in references:
            if is_valid_python_syntax(ref):
                stats['valid_references'] += 1
            else:
                stats['invalid_references'] += 1
    
    # Calculate syntax accuracy
    stats['syntax_accuracy'] = stats['valid_predictions'] / stats['total'] if stats['total'] > 0 else 0.0
    
    return stats


def get_syntax_errors(code):
    """
    Get detailed syntax error information.
    
    Args:
        code: Python code string
    
    Returns:
        Dictionary with error details or None if valid
    """
    try:
        ast.parse(code)
        return None
    except SyntaxError as e:
        return {
            'error_type': 'SyntaxError',
            'message': str(e.msg),
            'line': e.lineno,
            'offset': e.offset,
            'text': e.text
        }
    except Exception as e:
        return {
            'error_type': type(e).__name__,
            'message': str(e)
        }


def analyze_common_errors(predictions):
    """
    Analyze common syntax errors in predictions.
    
    Args:
        predictions: List of generated code strings
    
    Returns:
        Dictionary with error type frequencies
    """
    error_types = {}
    
    for pred in predictions:
        error_info = get_syntax_errors(pred)
        if error_info:
            error_type = error_info.get('message', 'unknown')
            error_types[error_type] = error_types.get(error_type, 0) + 1
    
    # Sort by frequency
    sorted_errors = sorted(error_types.items(), key=lambda x: x[1], reverse=True)
    
    return {
        'total_errors': sum(error_types.values()),
        'unique_error_types': len(error_types),
        'most_common': sorted_errors[:5] if sorted_errors else []
    }


def print_syntax_validation_report(stats):
    """
    Print a formatted syntax validation report.
    
    Args:
        stats: Validation statistics dictionary
    """
    print("\n" + "="*60)
    print("SYNTAX VALIDATION REPORT (BONUS)")
    print("="*60)
    print(f"Total predictions: {stats['total']}")
    print(f"Valid syntax: {stats['valid_predictions']} ({stats['syntax_accuracy']*100:.1f}%)")
    print(f"Invalid syntax: {stats['invalid_predictions']} ({(1-stats['syntax_accuracy'])*100:.1f}%)")
    
    if 'valid_references' in stats:
        print(f"\nReference code validity: {stats['valid_references']}/{stats['total']}")
    
    if stats['examples']['valid']:
        print("\n" + "-"*60)
        print("Example Valid Predictions:")
        print("-"*60)
        for ex in stats['examples']['valid'][:2]:
            print(f"\n[{ex['index']}]:")
            print(ex['code'][:200] + "..." if len(ex['code']) > 200 else ex['code'])
    
    if stats['examples']['invalid']:
        print("\n" + "-"*60)
        print("Example Invalid Predictions:")
        print("-"*60)
        for ex in stats['examples']['invalid'][:2]:
            print(f"\n[{ex['index']}]:")
            print(ex['code'][:200] + "..." if len(ex['code']) > 200 else ex['code'])
            
            error_info = get_syntax_errors(ex['code'])
            if error_info:
                print(f"Error: {error_info['message']}")
    
    print("="*60)
