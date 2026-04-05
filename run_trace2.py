import traceback

try:
    with open('test_vector_store.py', encoding='utf-8') as f:
        code = f.read()
    exec(code, {})
except BaseException as e:
    with open('exception.txt', 'w', encoding='utf-8') as f:
        f.write(traceback.format_exc())
    print("Caught exception and wrote to exception.txt")
