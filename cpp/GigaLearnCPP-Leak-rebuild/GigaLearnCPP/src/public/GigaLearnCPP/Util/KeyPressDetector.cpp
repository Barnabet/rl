#include "KeyPressDetector.h"

#ifdef _MSC_VER
#include <conio.h>

char GGL::KeyPressDetector::GetPressedChar() {
	return _getch();
}

#else
#include <unistd.h>
#include <termios.h>

char GGL::KeyPressDetector::GetPressedChar() {
	// BotEnv patch: without a TTY there is no keyboard. The old code busy-looped
	// (read(0) hits EOF instantly) while perror-flooding stderr with "tcsetattr"
	// messages, which burned a core AND corrupted interleaved stdout log lines.
	// Sleep this (detached) quit-key thread forever instead.
	if (!isatty(0)) {
		while (true)
			sleep(3600);
	}

	// https://stackoverflow.com/questions/421860/capture-characters-from-standard-input-without-waiting-for-enter-to-be-pressed
	char buf = 0;
	struct termios old = { 0 };
	if (tcgetattr(0, &old) < 0)
		perror("tcsetattr()");
	old.c_lflag &= ~ICANON;
	old.c_lflag &= ~ECHO;
	old.c_cc[VMIN] = 1;
	old.c_cc[VTIME] = 0;
	if (tcsetattr(0, TCSANOW, &old) < 0)
		perror("tcsetattr ICANON");
	if (read(0, &buf, 1) < 0)
		perror("read()");
	old.c_lflag |= ICANON;
	old.c_lflag |= ECHO;
	if (tcsetattr(0, TCSADRAIN, &old) < 0)
		perror("tcsetattr ~ICANON");
	return (buf);
}

#endif