(define (problem problem_name)
       (:domain domain_name)
       (:objects
			orange_drawer pink_book white_book robot1 yellow_drawer green_drawer rack1
			table1 tissue1
       )
       (:init
			(on white_book rack1)
			(drawer orange_drawer)
			(hand_free robot1)
			(in_drawer tissue1 green_drawer)
			(on pink_book rack1)
			(table table1)
			(rack rack1)
			(clear rack1)
			(clear pink_book)
			(drawer green_drawer)
			(drawer yellow_drawer)
			(clear white_book)
       )
       (:goal
            (and (on_table tissue1 table1) (on white_book pink_book))
       )
)
