CC=gcc
CFLAGS=-std=c99 -Wall -Wextra -O2
TARGET=neural
SRC=src/*.c

all: $(TARGET)

$(TARGET): $(SRC)
	$(CC) $(CFLAGS) -o $(TARGET) $(SRC) -lm

train: $(TARGET)
	./$(TARGET) --train data/ict_it_y1_marks.csv build/model.bin

predict: $(TARGET)
	./$(TARGET) --predict build/model.bin 7 5 85

clean:
	rm -f $(TARGET)

.PHONY: all train predict clean
