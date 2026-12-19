// Open the links to other sites in a new tab
document.querySelectorAll('a.reference.external[href^="http"]').forEach((a) => {
  a.target = "_blank";
  a.rel = "noopener";
});
