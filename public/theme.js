// Runs before first paint so a saved light theme doesn't flash dark. Dark is the default.
try {
  if (localStorage.getItem('theme') === 'light') document.documentElement.dataset.theme = 'light'
} catch {}
