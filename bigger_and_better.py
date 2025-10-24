if __name__ == "__main__":
    import time

    VALUES = int(10000)

    def my_func(i):
        for _ in range(i):
            pass

    slow_start = time.time()
    for a in range(VALUES):
        my_func(a)
    print(f"Slow: {time.time()-slow_start} seconds.")
    from concurrent.futures import ThreadPoolExecutor

    fast_start = time.time()
    with ThreadPoolExecutor(max_workers=10) as tpe:
        for i in range(VALUES):
            tpe.submit(my_func, i)
    print(f"Fast: {time.time()-fast_start} seconds.")
