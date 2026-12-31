import { useEffect, useState } from 'react';

const THEME_KEY = 'clinical-guidelines-theme';

function readStoredTheme(): boolean {
  try {
    return localStorage.getItem(THEME_KEY) === 'dark';
  } catch {
    return false;
  }
}

/** Manages dark/light theme preference synced with `document.documentElement` and localStorage. */
export function useTheme() {
  const [isDarkMode, setIsDarkMode] = useState(readStoredTheme);

  useEffect(() => {
    document.documentElement.classList.toggle('dark', isDarkMode);
    try {
      localStorage.setItem(THEME_KEY, isDarkMode ? 'dark' : 'light');
    } catch {
      // Theme persistence is best effort.
    }
  }, [isDarkMode]);

  return {
    isDarkMode,
    toggleTheme: () => setIsDarkMode((current) => !current),
  };
}
