import traceback

try:
    with open('test_vector_store.py') as f:
        code = f.read()
    exec(code, {})
except Exception as e:
    with open('exception.txt', 'w') as f:
        f.write(traceback.format_exc())
    print("Caught exception and wrote to exception.txt")
