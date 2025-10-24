# this is actually slower because they're really light operations

if __name__ == "__main__":
    import time

    VALUES = int(1_000_000)

    def my_func(i):
        return i**2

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
