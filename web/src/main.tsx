import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { App } from "./App";
import { leaving } from "./leave";
import "./styles.css";
import "./catalog.css";
import "./data.css";
import "./training.css";
import "./looks.css"; // last: the other looks change what the files above set

leaving.start(); // before any screen listens to the address

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
