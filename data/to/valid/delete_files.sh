#!/bin/bash

# This script deletes files with numbers greater than 99 in their names
# Format of files: problem_XXXXXX_*.npy where XXXXXX is a 6-digit number

# Loop through all matching files in the current directory
for file in problem_*.npy; do
    # Extract the number part using regex
    if [[ $file =~ problem_([0-9]{6})_ ]]; then
        number=${BASH_REMATCH[1]}
        
        # Remove leading zeros to compare as integer
        number_no_zeros=$(echo $number | sed 's/^0*//')
        
        # If the number is greater than 99, delete the file
        if [ $number_no_zeros -gt 99 ]; then
            echo "Deleting: $file (number: $number_no_zeros)"
            rm "$file"
        else
            echo "Keeping: $file (number: $number_no_zeros)"
        fi
    fi
done

echo "Deletion complete."
