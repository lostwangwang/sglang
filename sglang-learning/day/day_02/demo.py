import asyncio


async def hello():
    print("hello 协程开始")
    return 100


def main():
    result = hello()

    print("调用 hello() 后")
    print("result =", result)
    print("result 类型 =", type(result))

main()