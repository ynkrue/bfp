Here is a specific instruction set tailored for **Doxygen/Documentation** comments. This complements the previous file but focuses on the specific strictures of formal documentation generators.

You can save this as `DOXYGEN_GUIDELINES.md`.

---

# Doxygen & Formal Documentation Guidelines

## Overview

This document defines the standards for formatting and maintaining Doxygen-style documentation blocks. These instructions apply to headers utilizing syntax such as `/** ... */`, `///`, `@param`, `@return`, etc.

## Core Principles

### 1. Minimal Content Alteration

**Change as little of the technical meaning as possible.**
Doxygen blocks are often tied to specific API behaviors. Do not rewrite technical explanations unless they are factually incorrect.

* **Caution:** Never change the variable names following `@param`. This breaks the documentation build.

### 2. Conciseness in Briefs

**Keep `@brief` descriptions short and concise.**
The `@brief` tag is meant for a summary. Move detailed explanations to the main body (the `@details` section) if necessary.

* *Avoid:* `@brief This function is designed to take the input and calculate the final result.`
* *Preferred:* `@brief Calculates the final result from input.`

### 3. Spelling & Grammar

**Fix spelling without altering technical terms.**
Correct standard English typos. Be careful not to "correct" technical jargon, acronyms, or variable names that look like typos.

* *Fix:* `calcuates`  `calculates`
* *Ignore:* `int32_t`, `hal_init`, `ioctl`

### 4. Consistent Alignment & Formatting

**Align tags for readability.**
Visually align the descriptions of parameters and return values. This makes the source code easier to scan.

* **Tag Style:** Respect the existing file convention (use either `@` or `\` consistently, do not mix them).
* **Spacing:** Ensure there is a blank line between the `@brief` and the `@param` list.

---

## Specific Rules

### The `@brief` Tag

* Must be a single sentence.
* Should not end with a period unless it is a full sentence structure (Context dependent, but consistency is key).

### The `@param` and `@return` Tags

* **Format:** `@param [name] [description]`
* Align the descriptions vertically if possible.
* Do not capitalize the first letter of the parameter description unless it is a full sentence (maintain file consistency).

### Code Blocks (`@code`)

* **Do not modify** content inside `@code` or `@verbatim` blocks. These are strictly formatted examples.

---

## Examples

### Example A: Alignment and Spelling

**Original:**

```c
/**
 * @brief calcuates velocity
 * @param dist distance traveled
 * @param time  time taken to travel
 * @return the calculated velocity
 */

```

**Refactored:**

```c
/**
 * @brief Calculates velocity.
 * * @param dist Distance traveled
 * @param time Time taken to travel
 * @return The calculated velocity
 */

```

### Example B: Conciseness (Fixing Verbose Briefs)

**Original:**

```cpp
/**
 * @brief This method is responsible for checking if the user currently has a valid session ID in the database.
 * @param id The user ID
 */

```

**Refactored:**

```cpp
/**
 * @brief Checks if user has a valid session ID.
 * * @param id The user ID
 */

```

### Example C: Protecting Technical Names

**Original:**

```c
/**
 * @param hw_handle Handle for the HW interface
 */

```

**Refactored:**
*(No changes to `hw_handle` even if it looks like a typo)*

---


Important note: Check the repo first and adapt to the style already implemented. Don't deviate unnescessarily/without any good reason

most important rule: AVOID WRITING INCORRECT COMMENTS. If something seems fishy or unclear, list the occurences below in this file:

---

        ## Refactoring Summary

        ### Doxygen Comments Refactored:

        **Spelling Corrections:**
        - Fixed "Wraper" → "Wrapper" (3 occurrences in Handler.h and utils.h)
        - Fixed "ATENTION" → "ATTENTION" (1 occurrence in BalancedGEMV.cu)
        - Fixed "it's memory" → "its memory" (grammar - possessive, not contraction)

        **Capitalization Standardization:**
        - Capitalized sentences after bullet lists in \details sections:
        - "this matches" → "This matches" (3 occurrences in Handler.h)
        - Capitalized @brief descriptions:
        - "same as functions" → "Same as functions" (4 occurrences in KernelBase.h)
        - Standardized constructor/destructor descriptions:
        - "Default Constructor" → "Default constructor"
        - "Move Constructor" → "Move constructor"
        - "Move Assignment Operator" → "Move assignment operator"

        **Formatting Improvements:**
        - Removed `\n` from inline documentation text in Memory.h
        - Added periods for consistency in brief descriptions where appropriate
        - Improved @brief conciseness: "Manual naive matrix-vector" → "Manual matrix-vector" (removed redundant "naive")

        **Current Documentation Style Observed:**
        - @brief statements do NOT end with periods (consistent across codebase)
        - @param descriptions are capitalized and start immediately after parameter name
        - \details sections use bullet lists with proper capitalization
        - Both `@` and `\` tag styles are used (mixing is acceptable per file convention)

        ### No Issues Found:
        - All technical parameter names are preserved
        - No incorrect technical descriptions identified
        - Code blocks (@code/@verbatim) left untouched
        - Alignment of @param tags is consistent

        ---

        ## Potentially Unclear Comments (for review):

        None identified. All comments appear technically accurate and appropriately formatted.

