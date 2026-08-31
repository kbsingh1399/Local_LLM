CC ?= gcc
CXX ?= g++
CFLAGS = -O3 -mavx2 -mfma -fopenmp -D_CRT_SECURE_NO_WARNINGS -Wall -Wextra
LDFLAGS = -lm -lpsapi

TARGET = infer_engine.exe
SRCS = infer_engine.c

all: $(TARGET)

$(TARGET): $(SRCS)
	$(CC) $(CFLAGS) -o $(TARGET) $(SRCS) $(LDFLAGS)

clean:
	rm -f $(TARGET) *.o *.obj
