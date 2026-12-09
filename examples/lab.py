def CountPositive(values):
    total = 0
    for value in values:
        if value > 0:
            total += 1
    return total


def average(values):
    if not values:
        return 0.0
    return sum(values) / len(values)


def main():
    numbers = [3, -1, 0, 7, 2]
    count = CountPositive(numbers)
    mean = average(numbers)
    print("positive:", count)
    print("average:", mean)


if __name__ == "__main__":
    main()
