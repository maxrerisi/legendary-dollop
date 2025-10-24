if __name__ == "__main__":

    def my_func(i):
        print(i, i**2)

    for a in range(10):
        my_func(a)
    print("-" * 50)
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=5) as tpe:
        for i in range(10):
            tpe.submit(my_func, i)

"""with ThreadPoolExecutor(max_workers=5) as exe:
        exe.submit(cube,2)
        
        # Maps the method 'cube' with a list of values.
        result = exe.map(cube,values)
    
    for r in result:
      print(r)"""


# /Users/maxrerisi/Documents/ASR/Miller/Camera-Ready-Code/model_training/subset.py
