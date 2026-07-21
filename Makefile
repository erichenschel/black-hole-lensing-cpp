CXX ?= c++
PKG_CONFIG ?= pkg-config

CXXFLAGS ?= -std=c++17 -O3 -Wall -Wextra -pedantic
SDL_CFLAGS := $(shell $(PKG_CONFIG) --cflags sdl2)
SDL_LIBS := $(shell $(PKG_CONFIG) --libs sdl2)
GL_LIBS := -framework OpenGL

TARGET := black-hole-lensing
SRC := src/main.cpp

.PHONY: all clean run still

all: $(TARGET)

$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) $(SDL_CFLAGS) $< -o $@ $(SDL_LIBS) $(GL_LIBS)

run: $(TARGET)
	./$(TARGET)

still: $(TARGET)
	./$(TARGET) --ppm black-hole.ppm 960 640

clean:
	rm -f $(TARGET) *.ppm
